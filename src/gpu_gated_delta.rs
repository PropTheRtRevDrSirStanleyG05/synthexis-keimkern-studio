//! Single-step Gated DeltaNet recurrence counterpart for later `GpuEngine` integration.
//!
//! This module intentionally covers only the matrix-state recurrence. Learned q/k/v
//! projections, q/k normalization, sigmoid gates, sequence BPTT and optimizer updates
//! remain on the existing CPU path. State layout and operation ordering mirror
//! `gated_delta::GatedDeltaState::step` exactly.

const MAX_DIM: usize = 1024;
const MAX_CELLS: usize = 1_048_576;

/// Two-pass update/read WGSL. `input` is `[query, key, value, previous_state]`;
/// output is `[readout, next_state]`. The second entry point must execute after
/// `update` in a separate compute pass (dispatches in one pass have no global barrier).
pub const WGSL: &str = r#"
struct Params { key_dim: u32, value_dim: u32, alpha: f32, beta: f32, }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
fn hidden_offset() -> u32 { return p.key_dim + p.key_dim + p.value_dim; }
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  let cells = p.key_dim * p.value_dim;
  if (index >= cells) { return; }
  let row = index / p.key_dim;
  let col = index % p.key_dim;
  let base = hidden_offset() + row * p.key_dim;
  var key_projection = 0.0;
  for (var j = 0u; j < p.key_dim; j++) {
    key_projection += input[base + j] * input[p.key_dim + j];
  }
  let old_value = input[base + col];
  let key_value = input[p.key_dim + col];
  let value_value = input[p.key_dim + p.key_dim + row];
  let removal = p.beta * key_projection * key_value;
  let write_value = p.beta * value_value * key_value;
  output[p.value_dim + index] = p.alpha * (old_value - removal) + write_value;
}
@compute @workgroup_size(64)
fn readout(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= p.value_dim) { return; }
  var acc = 0.0;
  for (var col = 0u; col < p.key_dim; col++) {
    acc += output[p.value_dim + row * p.key_dim + col] * input[col];
  }
  output[row] = acc;
}
"#;

/// KeimKern's separate per-head component equation: normalize q/k, compute
/// `pred = S*k`, update `S' = decay*S + write*(v-pred)*k`, then read `S'*q`.
pub const KEIMKERN_WGSL: &str = r#"
struct Params { heads: u32, dim: u32, decay: f32, write: f32, scale: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(64)
fn keimkern_gdn_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let hidden = p.heads * p.dim;
  if (row >= hidden) { return; }
  let head = row / p.dim;
  let value_row = row % p.dim;
  let vector_base = head * p.dim;
  let state_base = 3u * hidden + head * p.dim * p.dim + value_row * p.dim;
  var q_norm_sq = 0.0;
  var k_norm_sq = 0.0;
  for (var j = 0u; j < p.dim; j++) {
    let qv = input[vector_base + j];
    let kv = input[hidden + vector_base + j];
    q_norm_sq += qv * qv;
    k_norm_sq += kv * kv;
  }
  let q_norm = max(sqrt(q_norm_sq), 1.0e-6);
  let k_norm = max(sqrt(k_norm_sq), 1.0e-6);
  var prediction = 0.0;
  for (var j = 0u; j < p.dim; j++) {
    prediction += input[state_base + j] * (input[hidden + vector_base + j] / k_norm);
  }
  let error = input[2u * hidden + row] - prediction;
  var readout = 0.0;
  for (var j = 0u; j < p.dim; j++) {
    let index = state_base + j;
    let key_value = input[hidden + vector_base + j] / k_norm;
    let updated = p.decay * input[index] + p.write * error * key_value;
    output[hidden + index - 3u * hidden] = updated;
    readout += updated * (input[vector_base + j] / q_norm);
  }
  output[row] = p.scale * readout;
}
"#;

pub(super) fn validate_keimkern(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    write: f32,
) -> Result<(usize, usize, usize, usize), String> {
    let hidden = heads
        .checked_mul(head_dim)
        .ok_or_else(|| "KeimKern Gated Delta vector size overflow".to_string())?;
    let state_len = hidden
        .checked_mul(head_dim)
        .ok_or_else(|| "KeimKern Gated Delta state size overflow".to_string())?;
    let input_len = hidden
        .checked_mul(3)
        .and_then(|size| size.checked_add(state_len))
        .ok_or_else(|| "KeimKern Gated Delta input size overflow".to_string())?;
    let output_len = hidden
        .checked_add(state_len)
        .ok_or_else(|| "KeimKern Gated Delta output size overflow".to_string())?;
    if heads == 0
        || head_dim == 0
        || head_dim > MAX_DIM
        || state_len > MAX_CELLS
        || [hidden, state_len, input_len, output_len]
            .iter()
            .any(|&size| size > u32::MAX as usize)
    {
        return Err("KeimKern Gated Delta dimensions exceed bounded WGSL limits".into());
    }
    for (name, actual, expected) in [
        ("query", q.len(), hidden),
        ("key", k.len(), hidden),
        ("value", v.len(), hidden),
        ("state", state.len(), state_len),
    ] {
        if actual != expected {
            return Err(format!(
                "KeimKern Gated Delta {name} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    if !decay.is_finite()
        || !write.is_finite()
        || q.iter()
            .chain(k)
            .chain(v)
            .chain(state)
            .any(|value| !value.is_finite())
    {
        return Err("KeimKern Gated Delta inputs and gates must be finite".into());
    }
    Ok((hidden, state_len, input_len, output_len))
}

pub fn cpu_keimkern_step(
    heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    state: &[f32],
    decay: f32,
    write: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let (hidden, state_len, _, _) =
        validate_keimkern(heads, head_dim, q, k, v, state, decay, write)?;
    let mut output = vec![0.0; hidden];
    let mut next_state = vec![0.0; state_len];
    let scale = 1.0 / (head_dim as f32).sqrt();
    for head in 0..heads {
        let vector_base = head * head_dim;
        let q_raw = &q[vector_base..vector_base + head_dim];
        let k_raw = &k[vector_base..vector_base + head_dim];
        let q_norm = q_raw
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            .max(1.0e-6);
        let k_norm = k_raw
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt()
            .max(1.0e-6);
        let state_base = head * head_dim * head_dim;
        for row in 0..head_dim {
            let row_base = state_base + row * head_dim;
            let prediction = (0..head_dim)
                .map(|col| state[row_base + col] * k_raw[col] / k_norm)
                .sum::<f32>();
            let error = v[vector_base + row] - prediction;
            let mut readout = 0.0;
            for col in 0..head_dim {
                let updated = decay * state[row_base + col] + write * error * k_raw[col] / k_norm;
                if !updated.is_finite() {
                    return Err("KeimKern Gated Delta state update overflowed".into());
                }
                next_state[row_base + col] = updated;
                readout += updated * q_raw[col] / q_norm;
            }
            output[vector_base + row] = scale * readout;
            if !output[vector_base + row].is_finite() {
                return Err("KeimKern Gated Delta readout overflowed".into());
            }
        }
    }
    Ok((output, next_state))
}

fn validate(
    key_dim: usize,
    value_dim: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    state: &[f32],
    alpha: f32,
    beta: f32,
) -> Result<usize, String> {
    let cells = key_dim
        .checked_mul(value_dim)
        .ok_or_else(|| "Gated Delta GPU state dimensions overflow".to_string())?;
    if key_dim == 0
        || value_dim == 0
        || key_dim > MAX_DIM
        || value_dim > MAX_DIM
        || cells > MAX_CELLS
    {
        return Err(format!(
            "Gated Delta GPU dimensions must be 1–{MAX_DIM}, with at most {MAX_CELLS} state cells"
        ));
    }
    for (name, actual, expected) in [
        ("query", query.len(), key_dim),
        ("key", key.len(), key_dim),
        ("value", value.len(), value_dim),
        ("state", state.len(), cells),
    ] {
        if actual != expected {
            return Err(format!(
                "Gated Delta GPU {name} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    if !alpha.is_finite()
        || !(0.0..=1.0).contains(&alpha)
        || !beta.is_finite()
        || !(0.0..=1.0).contains(&beta)
    {
        return Err("Gated Delta GPU gates must be finite and in [0, 1]".into());
    }
    if query
        .iter()
        .chain(key)
        .chain(value)
        .chain(state)
        .any(|x| !x.is_finite())
    {
        return Err("Gated Delta GPU inputs must be finite".into());
    }
    // WGSL uses u32 offsets and the uniform/storage bindings use bounded byte sizes.
    let input_len = key_dim
        .checked_mul(2)
        .and_then(|n| n.checked_add(value_dim))
        .and_then(|n| n.checked_add(cells))
        .ok_or_else(|| "Gated Delta GPU input size overflow".to_string())?;
    let output_len = cells
        .checked_add(value_dim)
        .ok_or_else(|| "Gated Delta GPU output size overflow".to_string())?;
    if input_len > u32::MAX as usize || output_len > u32::MAX as usize {
        return Err("Gated Delta GPU offsets exceed WGSL u32 indexing".into());
    }
    Ok(cells)
}

/// Exact CPU reference for the recurrence. Returns `(readout, next_state)` and
/// does not mutate the caller's state. Invalid or non-finite results return an error.
pub fn cpu_step(
    key_dim: usize,
    value_dim: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    state: &[f32],
    alpha: f32,
    beta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let cells = validate(key_dim, value_dim, query, key, value, state, alpha, beta)?;
    let mut next = vec![0.0; cells];
    for row in 0..value_dim {
        let start = row * key_dim;
        let previous = &state[start..start + key_dim];
        let projection: f32 = previous.iter().zip(key).map(|(s, k)| s * k).sum();
        if !projection.is_finite() {
            return Err("Gated Delta GPU reference state update overflowed".into());
        }
        for col in 0..key_dim {
            let removal = beta * projection * key[col];
            let write_value = beta * value[row] * key[col];
            let updated = alpha * (previous[col] - removal) + write_value;
            if !updated.is_finite() {
                return Err("Gated Delta GPU reference state update overflowed".into());
            }
            next[start + col] = updated;
        }
    }
    let mut readout = vec![0.0; value_dim];
    for row in 0..value_dim {
        readout[row] = next[row * key_dim..(row + 1) * key_dim]
            .iter()
            .zip(query)
            .map(|(s, q)| s * q)
            .sum();
        if !readout[row].is_finite() {
            return Err("Gated Delta GPU reference readout overflowed".into());
        }
    }
    Ok((readout, next))
}

/// Dispatch on a caller-owned device/queue so a persistent GPU engine can reuse
/// its device. Creates request-local pipeline/buffers; integration should cache
/// the pipeline/layout in `GpuEngine` for production. Any GPU error is returned
/// so the caller can select `cpu_step` without mutating persistent state.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn try_step(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    key_dim: usize,
    value_dim: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    state: &[f32],
    alpha: f32,
    beta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    use wgpu::util::DeviceExt;
    let cells = validate(key_dim, value_dim, query, key, value, state, alpha, beta)?;
    let mut packed = Vec::with_capacity(key_dim * 2 + value_dim + cells);
    packed.extend_from_slice(query);
    packed.extend_from_slice(key);
    packed.extend_from_slice(value);
    packed.extend_from_slice(state);
    let output_len = cells
        .checked_add(value_dim)
        .ok_or("Gated Delta GPU output size overflow")?;
    let uniform = Params {
        key_dim: key_dim as u32,
        value_dim: value_dim as u32,
        alpha,
        beta,
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gated-delta-step"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gated-delta-layout"),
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
        label: Some("gated-delta-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let update = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gated-delta-update"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("update"),
        compilation_options: Default::default(),
        cache: None,
    });
    let readout = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gated-delta-readout"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("readout"),
        compilation_options: Default::default(),
        cache: None,
    });
    let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gated-delta-params"),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("gated-delta-input"),
        contents: bytemuck::cast_slice(&packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gated-delta-output"),
        size: (output_len * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gated-delta-readback"),
        size: (output_len * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gated-delta-bind"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gated-delta-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gated-delta-update-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&update);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(((cells as u32) + 63) / 64, 1, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gated-delta-readout-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&readout);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(((value_dim as u32) + 63) / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, (output_len * 4) as u64);
    queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("Gated Delta GPU readback callback failed: {e}"))?
        .map_err(|e| format!("Gated Delta GPU readback mapping failed: {e}"))?;
    let mapped = slice.get_mapped_range();
    let values: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    staging.unmap();
    let result = (values[..value_dim].to_vec(), values[value_dim..].to_vec());
    if result.0.iter().chain(&result.1).any(|x| !x.is_finite()) {
        return Err("Gated Delta GPU produced non-finite output".into());
    }
    Ok(result)
}

#[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
pub fn try_step(
    _key_dim: usize,
    _value_dim: usize,
    _query: &[f32],
    _key: &[f32],
    _value: &[f32],
    _state: &[f32],
    _alpha: f32,
    _beta: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    Err("built without the wgpu GPU feature".into())
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    key_dim: u32,
    value_dim: u32,
    alpha: f32,
    beta: f32,
}

#[cfg(test)]
mod tests {
    use super::{cpu_keimkern_step, cpu_step, KEIMKERN_WGSL, WGSL};
    #[test]
    fn cpu_reference_matches_documented_nontrivial_recurrence() {
        let (output, state) = cpu_step(
            2,
            2,
            &[2.0, -1.0],
            &[1.0, 1.0],
            &[8.0, -4.0],
            &[2.0, 3.0, 4.0, 5.0],
            0.5,
            0.25,
        )
        .unwrap();
        assert_eq!(state, vec![2.375, 2.875, -0.125, 0.375]);
        assert_eq!(output, vec![1.875, -0.625]);
    }
    #[test]
    fn invalid_shapes_gates_and_nonfinite_inputs_are_rejected() {
        assert!(cpu_step(0, 1, &[], &[], &[1.0], &[], 0.5, 0.5).is_err());
        assert!(cpu_step(2, 1, &[1.0], &[1.0, 1.0], &[1.0], &[0.0, 0.0], 0.5, 0.5).is_err());
        assert!(cpu_step(1, 1, &[1.0], &[1.0], &[1.0], &[0.0], 1.1, 0.5).is_err());
        assert!(cpu_step(1, 1, &[f32::NAN], &[1.0], &[1.0], &[0.0], 0.5, 0.5).is_err());
    }
    #[test]
    fn wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("WGSL validation");
        let component_module =
            naga::front::wgsl::parse_str(KEIMKERN_WGSL).expect("KeimKern Gated Delta WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&component_module)
        .expect("KeimKern Gated Delta WGSL validation");
    }
    #[test]
    fn keimkern_component_reference_matches_its_distinct_normalized_recurrence() {
        let (output, state) =
            cpu_keimkern_step(1, 1, &[2.0], &[3.0], &[4.0], &[5.0], 0.5, 0.25).unwrap();
        assert_eq!(state, vec![2.25]);
        assert_eq!(output, vec![2.25]);
        assert!(cpu_keimkern_step(1, 1, &[f32::NAN], &[1.0], &[1.0], &[0.0], 0.5, 0.2).is_err());
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn adapter_parity_when_available() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Some(a) => a,
            None => return,
        };
        let (device, queue) = match pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("gated-delta-parity"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )) {
            Ok(pair) => pair,
            Err(_) => return,
        };
        let input = ([0.3, -0.8], [0.5, 0.4], [0.7, -0.2], [0.2, 0.1, -0.3, 0.8]);
        let cpu = cpu_step(2, 2, &input.0, &input.1, &input.2, &input.3, 0.72, 0.31).unwrap();
        let gpu = super::try_step(
            &device, &queue, 2, 2, &input.0, &input.1, &input.2, &input.3, 0.72, 0.31,
        )
        .unwrap();
        for (a, b) in cpu.0.iter().chain(&cpu.1).zip(gpu.0.iter().chain(&gpu.1)) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn cached_keimkern_component_dispatch_matches_cpu_if_adapter_exists() {
        if !crate::gpu::probe().available {
            return;
        }
        let (heads, dim) = (2, 3);
        let q = vec![0.2, -0.1, 0.4, 0.3, 0.7, -0.2];
        let k = vec![-0.2, 0.5, 0.3, 0.6, -0.1, 0.2];
        let v = vec![0.4, -0.6, 0.1, 0.3, 0.7, -0.2];
        let state: Vec<f32> = (0..heads * dim * dim)
            .map(|index| (index as f32 - 4.0) * 0.03)
            .collect();
        let expected = cpu_keimkern_step(heads, dim, &q, &k, &v, &state, 0.73, 0.19).unwrap();
        let actual =
            crate::gpu::keimkern_gated_delta_step_gpu(heads, dim, &q, &k, &v, &state, 0.73, 0.19)
                .expect("cached KeimKern Gated Delta dispatch");
        for (left, right) in expected
            .0
            .iter()
            .chain(&expected.1)
            .zip(actual.0.iter().chain(&actual.1))
        {
            assert!((left - right).abs() < 1e-5, "{left} != {right}");
        }
    }
}
