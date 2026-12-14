//! Token-step GPU counterpart for the LIV depthwise causal convolution.
//!
//! This module deliberately covers only the LIV input transform. The surrounding
//! Chimera recurrence, state carry, conditioning, projections, residual, and
//! readout remain owned by the existing CPU token-step path.
//!
//! `history` is flattened oldest-to-newest with shape `[history_len, channels]`;
//! only the newest `width - 1` rows are needed. Slot zero of the filter multiplies
//! the current input, matching `KeimModel::step_embedding_with_hidden`.

/// WGSL compute kernel: one invocation per channel. Read-only data is packed as
/// `input | history | weights | input_scale`; output is one value per channel.
pub const LIV_TOKEN_STEP_WGSL: &str = r#"
struct Params { channels: u32, width: u32, history_len: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> data: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn liv_token_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.channels) { return; }
  let history_offset = p.channels;
  let weights_offset = history_offset + p.history_len * p.channels;
  let scale_offset = weights_offset + p.channels * p.width;
  var acc = data[c] * data[scale_offset + c];
  for (var s = 0u; s < p.width; s++) {
    var src = 0.0;
    if (s == 0u) {
      src = data[c];
    } else if (s <= p.history_len) {
      let row = p.history_len - s;
      src = data[history_offset + row * p.channels + c];
    }
    acc += data[weights_offset + c * p.width + s] * src;
  }
  output[c] = acc;
}
"#;

fn checked_len(a: usize, b: usize, label: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("LIV {label} size overflow"))
}

pub(super) fn validate_liv_token_step(
    channels: usize,
    width: usize,
    input: &[f32],
    history: &[f32],
    history_len: usize,
    weights: &[f32],
    input_scale: &[f32],
) -> Result<(), String> {
    if channels == 0 || width == 0 {
        return Err("LIV channels and width must be greater than zero".into());
    }
    for (name, size) in [
        ("channels", channels),
        ("width", width),
        ("history length", history_len),
    ] {
        if size > u32::MAX as usize {
            return Err(format!("LIV {name} exceeds the shader index width"));
        }
    }
    let expected_history = checked_len(channels, history_len, "history")?;
    let expected_weights = checked_len(channels, width, "weights")?;
    for (name, actual, expected) in [
        ("input", input.len(), channels),
        ("history", history.len(), expected_history),
        ("weights", weights.len(), expected_weights),
        ("input scale", input_scale.len(), channels),
    ] {
        if actual != expected {
            return Err(format!(
                "LIV {name} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    let packed_len = input
        .len()
        .checked_add(history.len())
        .and_then(|size| size.checked_add(weights.len()))
        .and_then(|size| size.checked_add(input_scale.len()))
        .ok_or_else(|| "LIV packed input size overflow".to_string())?;
    if packed_len > u32::MAX as usize {
        return Err("LIV packed input exceeds shader offset width".into());
    }
    if input
        .iter()
        .chain(history)
        .chain(weights)
        .chain(input_scale)
        .any(|value| !value.is_finite())
    {
        return Err("LIV inputs, weights, and scales must be finite".into());
    }
    Ok(())
}

fn validate_storage_buffer_limit(
    label: &str,
    bytes: u64,
    max_buffer_size: u64,
    max_storage_buffer_binding_size: u64,
) -> Result<(), String> {
    if bytes > max_buffer_size || bytes > max_storage_buffer_binding_size {
        return Err(format!("LIV {label} exceeds device buffer or storage-binding limits"));
    }
    Ok(())
}

/// Exact scalar-order CPU reference for the LIV transform used at each
/// effective token layer. Missing older history positions are zero-padded.
pub fn cpu_liv_token_step(
    channels: usize,
    width: usize,
    input: &[f32],
    history: &[f32],
    history_len: usize,
    weights: &[f32],
    input_scale: &[f32],
) -> Result<Vec<f32>, String> {
    validate_liv_token_step(
        channels,
        width,
        input,
        history,
        history_len,
        weights,
        input_scale,
    )?;
    let mut output = vec![0.0; channels];
    for c in 0..channels {
        let mut acc = input[c] * input_scale[c];
        for s in 0..width {
            let src = if s == 0 {
                input[c]
            } else if s <= history_len {
                history[(history_len - s) * channels + c]
            } else {
                0.0
            };
            acc += weights[c * width + s] * src;
        }
        output[c] = acc;
    }
    Ok(output)
}

/// Execute the operation using an already-created wgpu device and queue.
/// The caller (normally the persistent `GpuEngine`) owns device lifetime and
/// may cache the pipeline/layout; this narrow helper creates request buffers
/// and submits a single dispatch. Returns an error on unsupported dimensions
/// or readback/device failures rather than silently changing arithmetic.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn gpu_liv_token_step(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    channels: usize,
    width: usize,
    input: &[f32],
    history: &[f32],
    history_len: usize,
    weights: &[f32],
    input_scale: &[f32],
) -> Result<Vec<f32>, String> {
    use wgpu::util::DeviceExt;
    validate_liv_token_step(
        channels,
        width,
        input,
        history,
        history_len,
        weights,
        input_scale,
    )?;
    if channels > device.limits().max_compute_workgroups_per_dimension as usize * 64 {
        return Err("LIV dispatch exceeds the device workgroup limit".into());
    }
    let bytes = |n: usize| -> Result<u64, String> {
        n.checked_mul(4)
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| "LIV buffer size overflow".into())
    };
    let packed_len = input
        .len()
        .checked_add(history.len())
        .and_then(|size| size.checked_add(weights.len()))
        .and_then(|size| size.checked_add(input_scale.len()))
        .ok_or_else(|| "LIV packed input size overflow".to_string())?;
    if packed_len > u32::MAX as usize {
        return Err("LIV packed input exceeds device buffer/index limits".into());
    }
    let limits = device.limits();
    validate_storage_buffer_limit(
        "packed input",
        bytes(packed_len)?,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )?;
    let output_bytes = bytes(channels)?;
    validate_storage_buffer_limit(
        "output",
        output_bytes,
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size as u64,
    )?;
    let mut packed = Vec::with_capacity(packed_len);
    packed.extend_from_slice(input);
    packed.extend_from_slice(history);
    packed.extend_from_slice(weights);
    packed.extend_from_slice(input_scale);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("liv-token-step"),
        source: wgpu::ShaderSource::Wgsl(LIV_TOKEN_STEP_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("liv-token-step-layout"),
        entries: &[
            buffer_layout(0, wgpu::BufferBindingType::Uniform),
            buffer_layout(1, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_layout(2, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("liv-token-step-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("liv-token-step"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("liv_token_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let params = [channels as u32, width as u32, history_len as u32, 0u32];
    let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("liv-token-step-params"),
        contents: bytemuck::cast_slice(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let data_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("liv-token-step-packed-inputs"),
        contents: bytemuck::cast_slice(&packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liv-token-step-output"),
        size: output_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liv-token-step-readback"),
        size: output_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("liv-token-step-bind-group"),
        layout: &layout,
        entries: &[
            binding(0, &params_buf),
            binding(1, &data_buf),
            binding(2, &output_buf),
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("liv-token-step-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("liv-token-step-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(((channels as u32) + 63) / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buf, 0, &readback, 0, output_bytes);
    queue.submit(Some(encoder.finish()));
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("LIV readback callback failed: {e}"))?
        .map_err(|e| format!("LIV readback failed: {e}"))?;
    let mapped = slice.get_mapped_range();
    let output = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    readback.unmap();
    debug_assert_eq!(output.len(), channels);
    Ok(output)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn buffer_layout(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_matches_causal_liv_equation_and_zero_pads() {
        let got = cpu_liv_token_step(
            2,
            3,
            &[2.0, -1.0],
            &[3.0, 4.0, 5.0, 6.0],
            2,
            &[1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            &[0.25, 2.0],
        )
        .unwrap();
        assert_eq!(
            got,
            vec![
                2.0 * 0.25 + 1.0 * 2.0 + 2.0 * 5.0 + 3.0 * 3.0,
                -1.0 * 2.0 + (-1.0) * -1.0 + 0.5 * 6.0 + 2.0 * 4.0
            ]
        );
    }

    #[test]
    fn rejects_bad_shapes_and_overflow() {
        assert!(cpu_liv_token_step(0, 1, &[], &[], 0, &[], &[]).is_err());
        assert!(cpu_liv_token_step(2, 2, &[0.0], &[], 0, &[0.0; 4], &[1.0; 2]).is_err());
        assert!(cpu_liv_token_step(usize::MAX, 2, &[], &[], 0, &[], &[]).is_err());
    }

    #[test]
    fn storage_buffer_limit_checks_both_buffer_and_binding_sizes() {
        assert!(validate_storage_buffer_limit("packed input", 64, 128, 32).is_err());
        assert!(validate_storage_buffer_limit("output", 64, 32, 128).is_err());
        assert!(validate_storage_buffer_limit("packed input", 32, 64, 64).is_ok());
    }

    #[test]
    fn wgsl_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(LIV_TOKEN_STEP_WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL validation");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn cached_engine_dispatch_matches_cpu_if_adapter_is_available() {
        if !crate::gpu::probe().available {
            return;
        }
        let (channels, width, history_len) = (3, 4, 2);
        let input = [0.2, -0.4, 0.7];
        let history = [0.1, 0.3, -0.2, -0.5, 0.6, 0.8];
        let weights: Vec<f32> = (0..channels * width)
            .map(|index| (index as f32 - 5.0) * 0.02)
            .collect();
        let input_scale = [0.9, -0.1, 0.3];
        let expected = cpu_liv_token_step(
            channels,
            width,
            &input,
            &history,
            history_len,
            &weights,
            &input_scale,
        )
        .unwrap();
        let actual = crate::gpu::liv_token_step_gpu(
            channels,
            width,
            &input,
            &history,
            history_len,
            &weights,
            &input_scale,
        )
        .expect("cached LIV dispatch");
        for (left, right) in expected.iter().zip(actual) {
            assert!((left - right).abs() < 1e-5, "{left} != {right}");
        }
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn adapter_parity_when_adapter_exists() {
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        else {
            eprintln!("skipping GPU parity: no adapter");
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("liv-parity-test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) else {
            eprintln!("skipping GPU parity: adapter device unavailable");
            return;
        };
        let args = (
            2,
            3,
            vec![2.0, -1.0],
            vec![3.0, 4.0, 5.0, 6.0],
            2,
            vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            vec![0.25, 2.0],
        );
        let cpu =
            cpu_liv_token_step(args.0, args.1, &args.2, &args.3, args.4, &args.5, &args.6).unwrap();
        let gpu = gpu_liv_token_step(
            &device, &queue, args.0, args.1, &args.2, &args.3, args.4, &args.5, &args.6,
        )
        .unwrap();
        for (a, b) in cpu.iter().zip(gpu) {
            assert!((a - b).abs() <= 1e-5, "CPU={a} GPU={b}");
        }
    }
}
