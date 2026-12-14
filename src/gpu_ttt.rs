//! Narrow GPU counterpart for the head-split TTT recurrence in `keimkern`.
//!
//! This module covers the recurrence after q/k/v and scalar decay/write gates
//! have been projected. Projection, training/backpropagation, and optimizer
//! work remain on CPU. The module is standalone until explicitly wired into
//! `lib.rs` and the persistent `GpuEngine`.

/// Exact CPU reference for one TTT fast-weight update and read.
///
/// `q`, `k`, and `v` are head-major vectors of length `heads * head_dim`;
/// `state` contains row-major `[head_dim, head_dim]` matrices per head. Per
/// head, `pred = state * k`, `err = v - pred`,
/// `S' = decay*S + eta*err*k^T/(dot(k,k)+1)`, and
/// `y = (S' * q)/sqrt(head_dim)`. This is the `COMP_TTT` path in
/// `KeimModel::forward_comp` (not the separate TttHiddenStateMixer layer).
pub fn cpu_step(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    eta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    validate(heads, head_dim, q, k, v, state, decay, eta)?;
    let hidden = heads * head_dim;
    let mut output = vec![0.0; hidden];
    let mut next = vec![0.0; state.len()];
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..heads {
        let vector_off = head * head_dim;
        let state_off = head * head_dim * head_dim;
        let denom = k[vector_off..vector_off + head_dim]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            + 1.0;
        for row in 0..head_dim {
            let row_off = state_off + row * head_dim;
            let mut predicted = 0.0;
            for col in 0..head_dim {
                predicted += state[row_off + col] * k[vector_off + col];
            }
            let error = v[vector_off + row] - predicted;
            let mut read = 0.0;
            for col in 0..head_dim {
                let index = row_off + col;
                let updated = decay * state[index] + eta * error * k[vector_off + col] / denom;
                next[index] = updated;
                read += updated * q[vector_off + col];
            }
            output[vector_off + row] = scale * read;
        }
    }
    if output.iter().chain(&next).any(|value| !value.is_finite()) {
        return Err("TTT recurrence produced non-finite output or state".into());
    }
    Ok((output, next))
}

pub(super) fn validate(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    eta: f32,
) -> Result<(usize, usize), String> {
    if heads == 0 || head_dim == 0 {
        return Err("TTT heads and head dimension must be greater than zero".into());
    }
    let hidden = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "TTT vector size overflow".to_string())?;
    let state_len = hidden
        .checked_mul(head_dim)
        .ok_or_else(|| "TTT state size overflow".to_string())?;
    for (name, actual, expected) in [
        ("q", q.len(), hidden),
        ("k", k.len(), hidden),
        ("v", v.len(), hidden),
        ("state", state.len(), state_len),
    ] {
        if actual != expected {
            return Err(format!(
                "TTT {name} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    if !decay.is_finite()
        || !eta.is_finite()
        || q.iter()
            .chain(k)
            .chain(v)
            .chain(state)
            .any(|x| !x.is_finite())
    {
        return Err("TTT inputs and gates must be finite".into());
    }
    if [heads, head_dim, hidden, state_len]
        .iter()
        .any(|&n| n > u32::MAX as usize)
    {
        return Err("TTT dimensions exceed WGSL index width".into());
    }
    Ok((hidden, state_len))
}

/// WGSL implementation of the TTT recurrence. Input storage layout is
/// `[q(hidden), k(hidden), v(hidden), state(heads*head_dim*head_dim)]`;
/// output is `[y(hidden), updated_state(state_len)]`.
pub const WGSL: &str = r#"
struct Params { heads: u32, head_dim: u32, decay: f32, eta: f32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn ttt_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let hidden = P.heads * P.head_dim;
  if (row >= hidden) { return; }
  let head = row / P.head_dim;
  let i = row % P.head_dim;
  let voff = head * P.head_dim;
  let soff = head * P.head_dim * P.head_dim + i * P.head_dim;
  var denom = 1.0;
  for (var j = 0u; j < P.head_dim; j++) {
    let kval = src[hidden + voff + j];
    denom += kval * kval;
  }
  var predicted = 0.0;
  for (var j = 0u; j < P.head_dim; j++) {
    predicted += src[3u * hidden + soff + j] * src[hidden + voff + j];
  }
  let error = src[2u * hidden + row] - predicted;
  var read = 0.0;
  for (var j = 0u; j < P.head_dim; j++) {
    let index = soff + j;
    let updated = P.decay * src[3u * hidden + index]
      + P.eta * error * src[hidden + voff + j] / denom;
    dst[hidden + index] = updated;
    read += updated * src[voff + j];
  }
  dst[row] = read * inverseSqrt(f32(P.head_dim));
}
"#;

/// Dispatch this kernel on a caller-owned device/queue. A later `GpuEngine`
/// integration should retain its TTT pipeline and invoke this same binding
/// layout/entry point rather than creating a second adapter or engine.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn gpu_step(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    eta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    use wgpu::util::DeviceExt;
    let (hidden, state_len) = validate(heads, head_dim, q, k, v, state, decay, eta)?;
    let input_len = hidden
        .checked_mul(3)
        .and_then(|n| n.checked_add(state_len))
        .ok_or_else(|| "TTT input buffer size overflow".to_string())?;
    let output_len = hidden
        .checked_add(state_len)
        .ok_or_else(|| "TTT output buffer size overflow".to_string())?;
    let max_bytes = device.limits().max_storage_buffer_binding_size as u64;
    for (name, len) in [("input", input_len), ("output", output_len)] {
        let bytes = (len as u64)
            .checked_mul(4)
            .ok_or_else(|| format!("TTT {name} buffer size overflow"))?;
        if bytes > max_bytes || bytes > device.limits().max_buffer_size {
            return Err(format!("TTT {name} buffer exceeds device limit"));
        }
    }
    let max_dispatch = device.limits().max_compute_workgroups_per_dimension as usize * 64;
    if hidden > max_dispatch {
        return Err("TTT dispatch exceeds device workgroup limit".into());
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        heads: u32,
        head_dim: u32,
        decay: f32,
        eta: f32,
    }
    let params = Params {
        heads: heads as u32,
        head_dim: head_dim as u32,
        decay,
        eta,
    };
    let mut packed = Vec::with_capacity(input_len);
    packed.extend_from_slice(q);
    packed.extend_from_slice(k);
    packed.extend_from_slice(v);
    packed.extend_from_slice(state);
    let src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ttt-input"),
        contents: bytemuck::cast_slice(&packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ttt-output"),
        size: (output_len * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ttt-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ttt-recurrence"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ttt-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ttt-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ttt-step"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("ttt_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ttt-bind"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: dst.as_entire_binding(),
            },
        ],
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ttt-readback"),
        size: (output_len * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ttt-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ttt-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups((hidden.div_ceil(64)) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&dst, 0, &staging, 0, (output_len * 4) as u64);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("TTT readback callback failed: {e}"))?
        .map_err(|e| format!("TTT readback mapping failed: {e}"))?;
    let mapped = slice.get_mapped_range();
    let values = bytemuck::cast_slice::<u8, f32>(&mapped)[..output_len].to_vec();
    drop(mapped);
    staging.unmap();
    if values.iter().any(|value| !value.is_finite()) {
        return Err("TTT GPU recurrence produced non-finite output or state".into());
    }
    Ok((values[..hidden].to_vec(), values[hidden..].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recurrence_matches_hand_calculation_and_validates_shapes() {
        let (simple_y, simple_s) =
            cpu_step(1, 1, &[2.0], &[0.5], &[0.4], &[0.2], 0.5, 0.3).unwrap();
        assert!((simple_s[0] - 0.136).abs() < 1e-6);
        assert!((simple_y[0] - 0.272).abs() < 1e-6);
        let (y, s) = cpu_step(
            1,
            2,
            &[0.2, -0.1],
            &[0.5, 0.25],
            &[0.7, -0.3],
            &[0.1, 0.2, -0.4, 0.3],
            0.8,
            0.2,
        )
        .unwrap();
        assert_eq!(s.len(), 4);
        assert_eq!(y.len(), 2);
        assert!(cpu_step(1, 2, &[0.0], &[0.0; 2], &[0.0; 2], &[0.0; 4], 0.8, 0.2).is_err());
        assert!(cpu_step(0, 2, &[], &[], &[], &[], 0.8, 0.2).is_err());
        assert!(cpu_step(
            1,
            2,
            &[f32::NAN; 2],
            &[0.0; 2],
            &[0.0; 2],
            &[0.0; 4],
            0.8,
            0.2
        )
        .is_err());
        assert!(cpu_step(1, 1, &[1.0], &[0.0], &[0.0], &[2.0], f32::MAX, 0.0).is_err());
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn wgsl_parses_and_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(WGSL).expect("TTT WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("TTT WGSL validation");
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn cached_engine_dispatch_matches_cpu_if_adapter_is_available() {
        if !crate::gpu::probe().available {
            return;
        }
        let (heads, dim) = (2, 3);
        let q = vec![0.1, -0.3, 0.6, 0.2, 0.4, -0.5];
        let k = vec![-0.2, 0.5, 0.3, 0.6, -0.1, 0.2];
        let v = vec![0.4, -0.6, 0.1, 0.3, 0.7, -0.2];
        let state: Vec<f32> = (0..heads * dim * dim)
            .map(|i| (i as f32 - 4.0) * 0.03)
            .collect();
        let expected = cpu_step(heads, dim, &q, &k, &v, &state, 0.73, 0.19).unwrap();
        let actual = crate::gpu::ttt_step_gpu(heads, dim, &q, &k, &v, &state, 0.73, 0.19)
            .expect("cached TTT dispatch");
        for (left, right) in expected
            .0
            .iter()
            .chain(&expected.1)
            .zip(actual.0.iter().chain(&actual.1))
        {
            assert!((left - right).abs() < 1e-5, "{left} != {right}");
        }
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_matches_cpu_if_adapter_is_available() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        else {
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ttt-parity-test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) else {
            return;
        };
        let (heads, dim) = (2, 3);
        let q = vec![0.1, -0.3, 0.6, 0.2, 0.4, -0.5];
        let k = vec![-0.2, 0.5, 0.3, 0.6, -0.1, 0.2];
        let v = vec![0.4, -0.6, 0.1, 0.3, 0.7, -0.2];
        let state: Vec<f32> = (0..heads * dim * dim)
            .map(|i| (i as f32 - 4.0) * 0.03)
            .collect();
        let expected = cpu_step(heads, dim, &q, &k, &v, &state, 0.73, 0.19).unwrap();
        let actual = gpu_step(&device, &queue, heads, dim, &q, &k, &v, &state, 0.73, 0.19)
            .expect("GPU recurrence");
        for (a, b) in actual
            .0
            .iter()
            .chain(&actual.1)
            .zip(expected.0.iter().chain(&expected.1))
        {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }
}
