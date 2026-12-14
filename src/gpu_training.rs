//! Narrow GPU counterpart for the trainable core's elementwise Adam update.
//!
//! Gradient production and backpropagation remain in the existing CPU trainer.
//! This module accepts already-prepared gradients and applies exactly the Adam
//! equation used in `keimkern.rs`. The active trainer uses the cached
//! device/pipeline convenience API for core, common-input, and TTT parameter
//! groups on non-software GPU adapters; it still uploads and reads back state
//! each step. Averaging and global-norm clipping are implemented separately in
//! `gpu_gradient_norm.rs`.

#[cfg(all(feature = "gpu", not(target_os = "android")))]
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamUpdate {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub beta1_correction: f32,
    pub beta2_correction: f32,
    pub epsilon: f32,
    /// Coupled L2-style decay coefficient used by the existing trainer.
    pub weight_decay: f32,
}

impl AdamUpdate {
    /// Hyperparameters for one-based `step`, matching the core trainer.
    pub fn keimkern(learning_rate: f32, step: u32) -> Result<Self, String> {
        if step == 0 {
            return Err("Adam step must be one-based and greater than zero".into());
        }
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        Ok(Self {
            learning_rate,
            beta1,
            beta2,
            beta1_correction: 1.0 - beta1.powi(step.min(i32::MAX as u32) as i32),
            beta2_correction: 1.0 - beta2.powi(step.min(i32::MAX as u32) as i32),
            epsilon: 1.0e-8,
            weight_decay: 0.005,
        })
    }

    fn validate(self, len: usize) -> Result<(), String> {
        if len == 0 || len > u32::MAX as usize {
            return Err("Adam tensor length must fit the nonzero shader index range".into());
        }
        if !self.learning_rate.is_finite()
            || self.learning_rate < 0.0
            || !self.beta1.is_finite()
            || !(0.0..1.0).contains(&self.beta1)
            || !self.beta2.is_finite()
            || !(0.0..1.0).contains(&self.beta2)
            || !self.beta1_correction.is_finite()
            || self.beta1_correction <= 0.0
            || !self.beta2_correction.is_finite()
            || self.beta2_correction <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.weight_decay.is_finite()
            || self.weight_decay < 0.0
        {
            return Err("Adam hyperparameters are invalid or non-finite".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdamState {
    pub parameters: Vec<f32>,
    pub first_moment: Vec<f32>,
    pub second_moment: Vec<f32>,
}

fn validate_inputs(state: &AdamState, gradient: &[f32], update: AdamUpdate) -> Result<(), String> {
    let len = state.parameters.len();
    update.validate(len)?;
    for (name, actual) in [
        ("first moment", state.first_moment.len()),
        ("second moment", state.second_moment.len()),
        ("gradient", gradient.len()),
    ] {
        if actual != len {
            return Err(format!(
                "Adam {name} length mismatch: expected {len}, got {actual}"
            ));
        }
    }
    if state
        .parameters
        .iter()
        .chain(&state.first_moment)
        .chain(&state.second_moment)
        .chain(gradient)
        .any(|x| !x.is_finite())
    {
        return Err("Adam inputs must all be finite".into());
    }
    if state.second_moment.iter().any(|value| *value < 0.0) {
        return Err("Adam second moments must be nonnegative".into());
    }
    Ok(())
}

/// CPU oracle for the exact elementwise update used by `train_chimera`.
/// The caller supplies gradients after any desired averaging and norm clipping.
pub fn cpu_adam_update(
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
) -> Result<(), String> {
    validate_inputs(state, gradient, update)?;
    for i in 0..state.parameters.len() {
        let g = gradient[i];
        state.first_moment[i] = update.beta1 * state.first_moment[i] + (1.0 - update.beta1) * g;
        state.second_moment[i] =
            update.beta2 * state.second_moment[i] + (1.0 - update.beta2) * g * g;
        let mhat = state.first_moment[i] / update.beta1_correction;
        let vhat = state.second_moment[i] / update.beta2_correction;
        state.parameters[i] -= update.learning_rate
            * (mhat / (vhat.sqrt() + update.epsilon) + update.weight_decay * state.parameters[i]);
    }
    Ok(())
}

/// WGSL counterpart of `cpu_adam_update`. One invocation owns one parameter
/// and its two moment slots; all buffers are tightly packed f32 arrays.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const ADAM_WGSL: &str = r#"
struct Params {
  len: u32,
  beta1: f32,
  beta2: f32,
  beta1_correction: f32,
  beta2_correction: f32,
  learning_rate: f32,
  epsilon: f32,
  weight_decay: f32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> parameters: array<f32>;
@group(0) @binding(2) var<storage, read_write> first_moment: array<f32>;
@group(0) @binding(3) var<storage, read_write> second_moment: array<f32>;
@group(0) @binding(4) var<storage, read> gradient: array<f32>;
@compute @workgroup_size(64)
fn adam_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.len) { return; }
  let g = gradient[i];
  let m = P.beta1 * first_moment[i] + (1.0 - P.beta1) * g;
  let v = P.beta2 * second_moment[i] + (1.0 - P.beta2) * g * g;
  first_moment[i] = m;
  second_moment[i] = v;
  let mhat = m / P.beta1_correction;
  let vhat = v / P.beta2_correction;
  parameters[i] = parameters[i] - P.learning_rate *
    (mhat / (sqrt(vhat) + P.epsilon) + P.weight_decay * parameters[i]);
}
"#;

/// Dispatch the optimizer on a caller-owned persistent wgpu device/queue.
/// The caller owns the buffers and command submission lifetime; this routine
/// only constructs the small pipeline/bind group and encodes one dispatch.
/// Integrators should cache the pipeline in their engine rather than invoke
/// this helper per training step.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn encode_adam_update(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    parameter_buffer: &wgpu::Buffer,
    first_moment_buffer: &wgpu::Buffer,
    second_moment_buffer: &wgpu::Buffer,
    gradient_buffer: &wgpu::Buffer,
    len: usize,
    update: AdamUpdate,
) -> Result<(), String> {
    update.validate(len)?;
    let bytes = (len as u64)
        .checked_mul(4)
        .ok_or("Adam buffer size overflow")?;
    for (name, buffer) in [
        ("parameters", parameter_buffer),
        ("first moment", first_moment_buffer),
        ("second moment", second_moment_buffer),
        ("gradient", gradient_buffer),
    ] {
        if buffer.size() < bytes {
            return Err(format!(
                "Adam {name} buffer is too small: need {bytes} bytes"
            ));
        }
        if bytes > device.limits().max_storage_buffer_binding_size as u64
            || bytes > device.limits().max_buffer_size
        {
            return Err(format!("Adam {name} buffer exceeds device storage limits"));
        }
    }
    let params = GpuAdamParams {
        len: len as u32,
        beta1: update.beta1,
        beta2: update.beta2,
        beta1_correction: update.beta1_correction,
        beta2_correction: update.beta2_correction,
        learning_rate: update.learning_rate,
        epsilon: update.epsilon,
        weight_decay: update.weight_decay,
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("keimkern-adam-update"),
        source: wgpu::ShaderSource::Wgsl(ADAM_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("keimkern-adam-layout"),
        entries: &[
            buffer_layout(0, wgpu::BufferBindingType::Uniform),
            buffer_layout(1, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(2, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(3, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(4, wgpu::BufferBindingType::Storage { read_only: true }),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("keimkern-adam-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("keimkern-adam-update"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("adam_update"),
        compilation_options: Default::default(),
        cache: None,
    });
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("keimkern-adam-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("keimkern-adam-bind-group"),
        layout: &layout,
        entries: &[
            binding(0, &params_buffer),
            binding(1, parameter_buffer),
            binding(2, first_moment_buffer),
            binding(3, second_moment_buffer),
            binding(4, gradient_buffer),
        ],
    });
    let workgroups = (len as u32).div_ceil(64);
    if workgroups > device.limits().max_compute_workgroups_per_dimension {
        return Err("Adam dispatch exceeds device workgroup limit".into());
    }
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("keimkern-adam-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
    Ok(())
}

/// Execute one prepared-gradient Adam update and read the result back into
/// `state`. Temporary GPU buffers are created for this diagnostic/convenience
/// API and are not persistent; production training should retain buffers and
/// cache the compute pipeline while using [`encode_adam_update`] directly.
///
/// Host inputs are completely validated before GPU submission. GPU validation
/// and readback errors are returned when detectable; as with any device-lost
/// operation, a failure after submission cannot guarantee that the device did
/// no work, but the host `state` is only modified after all readbacks succeed.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn execute_adam_update(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
) -> Result<(), String> {
    execute_adam_update_inner(device, queue, state, gradient, update, None)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn execute_adam_update_inner(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
    cached_pipeline: Option<(&wgpu::BindGroupLayout, &wgpu::ComputePipeline)>,
) -> Result<(), String> {
    validate_inputs(state, gradient, update)?;
    let len = state.parameters.len();
    let bytes = (len as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or("Adam buffer size overflow")?;
    let limits = device.limits();
    if bytes > limits.max_buffer_size
        || bytes > limits.max_storage_buffer_binding_size as u64
        || (len as u32).div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return Err("Adam tensor exceeds device buffer or dispatch limits".into());
    }

    let make_storage = |label: &'static str, contents: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        })
    };
    let parameters = make_storage("adam-temp-parameters", &state.parameters);
    let first = make_storage("adam-temp-first-moment", &state.first_moment);
    let second = make_storage("adam-temp-second-moment", &state.second_moment);
    let grad = make_storage("adam-temp-gradient", gradient);
    let staging = ["parameters", "first-moment", "second-moment"].map(|label| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("adam-host-execute-encoder"),
    });
    if let Some((layout, pipeline)) = cached_pipeline {
        encode_adam_update_with_pipeline(
            device,
            &mut encoder,
            &parameters,
            &first,
            &second,
            &grad,
            len,
            update,
            layout,
            pipeline,
        )?;
    } else {
        encode_adam_update(
            device,
            &mut encoder,
            &parameters,
            &first,
            &second,
            &grad,
            len,
            update,
        )?;
    }
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    for (src, dst) in [&parameters, &first, &second].into_iter().zip(&staging) {
        encoder.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
    }
    queue.submit(Some(encoder.finish()));
    let _ = device.poll(wgpu::Maintain::Wait);

    if let Some(error) = pollster::block_on(device.pop_error_scope()) {
        return Err(format!("Adam GPU validation failed: {error}"));
    }
    let readback = |buffer: &wgpu::Buffer| -> Result<Vec<f32>, String> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("Adam readback callback failed: {e}"))?
            .map_err(|e| format!("Adam readback mapping failed: {e}"))?;
        let mapped = slice.get_mapped_range();
        let values = bytemuck::try_cast_slice::<u8, f32>(&mapped)
            .map_err(|e| format!("Adam readback data is invalid: {e}"))?
            .to_vec();
        drop(mapped);
        buffer.unmap();
        if values.len() != len {
            return Err("Adam readback length mismatch".into());
        }
        Ok(values)
    };
    let new_parameters = readback(&staging[0])?;
    let new_first = readback(&staging[1])?;
    let new_second = readback(&staging[2])?;
    if new_parameters
        .iter()
        .chain(&new_first)
        .chain(&new_second)
        .any(|value| !value.is_finite())
        || new_second.iter().any(|value| *value < 0.0)
    {
        return Err("Adam GPU output contains invalid values".into());
    }
    state.parameters = new_parameters;
    state.first_moment = new_first;
    state.second_moment = new_second;
    Ok(())
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
struct CachedAdamRuntime {
    _instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
static CACHED_ADAM_RUNTIME: OnceLock<Result<Mutex<CachedAdamRuntime>, String>> = OnceLock::new();

/// Dispatch one update on a lazily created, process-wide GPU device and cached
/// pipeline. Temporary state/gradient buffers are still uploaded and read
/// back for each call.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn execute_adam_update_cached(
    state: &mut AdamState,
    gradient: &[f32],
    update: AdamUpdate,
) -> Result<(), String> {
    let runtime = CACHED_ADAM_RUNTIME.get_or_init(|| {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok_or_else(|| "No GPU adapter is available for Adam".to_string())?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
                .map_err(|error| format!("Could not create Adam GPU device: {error}"))?;
        let (layout, pipeline) = create_adam_pipeline(&device);
        Ok(Mutex::new(CachedAdamRuntime {
            _instance: instance,
            device,
            queue,
            layout,
            pipeline,
        }))
    });
    let runtime = runtime.as_ref().map_err(Clone::clone)?;
    let runtime = runtime
        .lock()
        .map_err(|_| "Adam GPU runtime lock is poisoned".to_string())?;
    execute_adam_update_inner(
        &runtime.device,
        &runtime.queue,
        state,
        gradient,
        update,
        Some((&runtime.layout, &runtime.pipeline)),
    )
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuAdamParams {
    len: u32,
    beta1: f32,
    beta2: f32,
    beta1_correction: f32,
    beta2_correction: f32,
    learning_rate: f32,
    epsilon: f32,
    weight_decay: f32,
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn create_adam_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("keimkern-adam-update"),
        source: wgpu::ShaderSource::Wgsl(ADAM_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("keimkern-adam-layout"),
        entries: &[
            buffer_layout(0, wgpu::BufferBindingType::Uniform),
            buffer_layout(1, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(2, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(3, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(4, wgpu::BufferBindingType::Storage { read_only: true }),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("keimkern-adam-pipeline-layout"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("keimkern-adam-update"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("adam_update"),
        compilation_options: Default::default(),
        cache: None,
    });
    (layout, pipeline)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn encode_adam_update_with_pipeline(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    parameter_buffer: &wgpu::Buffer,
    first_moment_buffer: &wgpu::Buffer,
    second_moment_buffer: &wgpu::Buffer,
    gradient_buffer: &wgpu::Buffer,
    len: usize,
    update: AdamUpdate,
    layout: &wgpu::BindGroupLayout,
    pipeline: &wgpu::ComputePipeline,
) -> Result<(), String> {
    update.validate(len)?;
    let bytes = (len as u64)
        .checked_mul(4)
        .ok_or("Adam buffer size overflow")?;
    for (name, buffer) in [
        ("parameters", parameter_buffer),
        ("first moment", first_moment_buffer),
        ("second moment", second_moment_buffer),
        ("gradient", gradient_buffer),
    ] {
        if buffer.size() < bytes {
            return Err(format!(
                "Adam {name} buffer is too small: need {bytes} bytes"
            ));
        }
        if bytes > device.limits().max_storage_buffer_binding_size as u64
            || bytes > device.limits().max_buffer_size
        {
            return Err(format!("Adam {name} buffer exceeds device storage limits"));
        }
    }
    let workgroups = (len as u32).div_ceil(64);
    if workgroups > device.limits().max_compute_workgroups_per_dimension {
        return Err("Adam dispatch exceeds device workgroup limit".into());
    }
    let params = GpuAdamParams {
        len: len as u32,
        beta1: update.beta1,
        beta2: update.beta2,
        beta1_correction: update.beta1_correction,
        beta2_correction: update.beta2_correction,
        learning_rate: update.learning_rate,
        epsilon: update.epsilon,
        weight_decay: update.weight_decay,
    };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("keimkern-adam-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("keimkern-adam-bind-group"),
        layout,
        entries: &[
            binding(0, &params_buffer),
            binding(1, parameter_buffer),
            binding(2, first_moment_buffer),
            binding(3, second_moment_buffer),
            binding(4, gradient_buffer),
        ],
    });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("keimkern-adam-pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.dispatch_workgroups(workgroups, 1, 1);
    Ok(())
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

#[cfg(all(feature = "gpu", not(target_os = "android")))]
use wgpu::util::DeviceExt;

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (AdamState, Vec<f32>, AdamUpdate) {
        let state = AdamState {
            parameters: vec![0.5, -1.25, 0.0, 2.0],
            first_moment: vec![0.1, 0.0, -0.2, 0.3],
            second_moment: vec![0.2, 0.1, 0.3, 0.4],
        };
        (
            state,
            vec![-0.4, 0.2, 1.0, -0.5],
            AdamUpdate::keimkern(0.003, 7).unwrap(),
        )
    }

    #[test]
    fn cpu_reference_matches_trainer_equation() {
        let (mut state, gradient, update) = fixture();
        cpu_adam_update(&mut state, &gradient, update).unwrap();
        assert!((state.first_moment[0] - (0.9 * 0.1 + 0.1 * -0.4)).abs() < 1e-7);
        assert!((state.second_moment[0] - (0.999 * 0.2 + 0.001 * 0.16)).abs() < 1e-7);
        assert!(state.parameters.iter().all(|v| v.is_finite()));
        assert_ne!(state.parameters[0], 0.5);
    }

    #[test]
    fn rejects_malformed_or_nonfinite_inputs() {
        let (mut state, gradient, update) = fixture();
        assert!(cpu_adam_update(&mut state, &gradient[..3], update).is_err());
        let mut bad = gradient.clone();
        bad[0] = f32::NAN;
        assert!(cpu_adam_update(&mut state, &bad, update).is_err());
        assert!(AdamUpdate::keimkern(0.01, 0).is_err());
        assert!(AdamUpdate::keimkern(f32::NAN, 1)
            .unwrap()
            .validate(1)
            .is_err());
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn adam_shader_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(ADAM_WGSL).expect("WGSL parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL validation");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_adam_matches_cpu_when_adapter_is_available() {
        let instance = wgpu::Instance::default();
        let adapter = match pollster::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) {
            Some(adapter) => adapter,
            None => {
                eprintln!("skipping GPU Adam comparison: no adapter available");
                return;
            }
        };
        let (device, queue) = match pollster::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
        ) {
            Ok(pair) => pair,
            Err(error) => {
                eprintln!("skipping GPU Adam comparison: device request failed: {error}");
                return;
            }
        };
        let (mut gpu_state, gradient, update) = fixture();
        let mut cpu_state = gpu_state.clone();
        cpu_adam_update(&mut cpu_state, &gradient, update).unwrap();
        execute_adam_update(&device, &queue, &mut gpu_state, &gradient, update).unwrap();
        for (gpu, cpu) in gpu_state
            .parameters
            .iter()
            .zip(&cpu_state.parameters)
            .chain(gpu_state.first_moment.iter().zip(&cpu_state.first_moment))
            .chain(gpu_state.second_moment.iter().zip(&cpu_state.second_moment))
        {
            assert!((gpu - cpu).abs() < 2.0e-6, "GPU {gpu} != CPU {cpu}");
        }
    }

    #[test]
    fn cached_adam_api_matches_cpu_with_gpu_or_fallback() {
        let (mut actual, gradient, update) = fixture();
        let mut expected = actual.clone();
        cpu_adam_update(&mut expected, &gradient, update).unwrap();
        let _gpu_was_used =
            crate::gpu::adam_update_with_fallback(&mut actual, &gradient, update).unwrap();
        for (actual, expected) in actual
            .parameters
            .iter()
            .zip(&expected.parameters)
            .chain(actual.first_moment.iter().zip(&expected.first_moment))
            .chain(actual.second_moment.iter().zip(&expected.second_moment))
        {
            assert!((actual - expected).abs() < 2.0e-6, "{actual} != {expected}");
        }
    }
}
