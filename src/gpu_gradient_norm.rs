//! Global gradient averaging and norm clipping for the active trainer.
//!
//! Backpropagation remains on the CPU. This module moves the safe post-aggregation
//! operations to WebGPU: divide by the example count, compute a global L2 norm,
//! and clip the packed parameter-gradient vector. Host gradients are changed only
//! after successful readback, so the caller can safely fall back to the CPU.

#[cfg(all(feature = "gpu", not(target_os = "android")))]
use std::sync::{Mutex, OnceLock};

/// CPU reference matching the trainer's averaging-then-global-norm clip.
pub fn cpu_normalize_clip_gradient(
    gradient: &mut [f32],
    divisor: f32,
    max_norm: f32,
) -> Result<(), String> {
    validate(gradient, divisor, max_norm)?;
    let mut norm_squared = 0.0f64;
    for value in gradient.iter_mut() {
        *value /= divisor;
        norm_squared += (*value as f64) * (*value as f64);
    }
    let norm = norm_squared.sqrt() as f32;
    if norm > max_norm {
        let scale = max_norm / norm;
        for value in gradient {
            *value *= scale;
        }
    }
    Ok(())
}

fn validate(gradient: &[f32], divisor: f32, max_norm: f32) -> Result<(), String> {
    if gradient.is_empty() || gradient.len() > u32::MAX as usize {
        return Err("gradient length must fit the nonzero shader index range".into());
    }
    if !divisor.is_finite() || divisor <= 0.0 || !max_norm.is_finite() || max_norm < 0.0 {
        return Err("gradient divisor and norm limit must be finite and valid".into());
    }
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err("gradient values must be finite".into());
    }
    Ok(())
}

/// Average and clip with the cached GPU path. On error `gradient` is unchanged.
pub fn try_normalize_clip_gradient_cached(
    gradient: &mut [f32],
    divisor: f32,
    max_norm: f32,
) -> Result<(), String> {
    validate(gradient, divisor, max_norm)?;
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    {
        return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gpu::normalize_clip(gradient, divisor, max_norm)
        }))
        .map_err(|_| "GPU gradient normalization panicked; use CPU fallback".to_string())?;
    }
    #[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
    {
        let _ = (gradient, divisor, max_norm);
        Err("GPU gradient normalization is unavailable in this build".into())
    }
}

/// Average and clip on GPU when available, otherwise use the CPU reference.
/// Returns `true` only when WebGPU completed the operation.
pub fn normalize_clip_gradient_with_fallback(
    gradient: &mut [f32],
    divisor: f32,
    max_norm: f32,
) -> Result<bool, String> {
    if try_normalize_clip_gradient_cached(gradient, divisor, max_norm).is_ok() {
        return Ok(true);
    }
    cpu_normalize_clip_gradient(gradient, divisor, max_norm)?;
    Ok(false)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use wgpu::util::DeviceExt;

    const WORKGROUP: u32 = 64;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        len: u32,
        blocks: u32,
        divisor: f32,
        max_norm: f32,
        pad: [u32; 4],
    }

    struct Runtime {
        _instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        partial_layout: wgpu::BindGroupLayout,
        partial_pipeline: wgpu::ComputePipeline,
        scale_layout: wgpu::BindGroupLayout,
        scale_pipeline: wgpu::ComputePipeline,
        apply_layout: wgpu::BindGroupLayout,
        apply_pipeline: wgpu::ComputePipeline,
    }

    static RUNTIME: OnceLock<Result<Mutex<Runtime>, String>> = OnceLock::new();

    fn runtime() -> Result<&'static Mutex<Runtime>, String> {
        RUNTIME
            .get_or_init(|| {
                let instance = wgpu::Instance::default();
                let adapter =
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: false,
                        compatible_surface: None,
                    }))
                    .ok_or_else(|| {
                        "No GPU adapter is available for gradient normalization".to_string()
                    })?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|error| format!("Could not create gradient GPU device: {error}"))?;
                let (partial_layout, partial_pipeline) = pipeline(
                    &device,
                    "keimkern-gradient-partial",
                    PARTIAL_WGSL,
                    &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                    "partial_squares",
                );
                let (scale_layout, scale_pipeline) = pipeline(
                    &device,
                    "keimkern-gradient-scale",
                    SCALE_WGSL,
                    &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                    "global_scale",
                );
                let (apply_layout, apply_pipeline) = pipeline(
                    &device,
                    "keimkern-gradient-apply",
                    APPLY_WGSL,
                    &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                    "apply_scale",
                );
                Ok(Mutex::new(Runtime {
                    _instance: instance,
                    device,
                    queue,
                    partial_layout,
                    partial_pipeline,
                    scale_layout,
                    scale_pipeline,
                    apply_layout,
                    apply_pipeline,
                }))
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn pipeline(
        device: &wgpu::Device,
        label: &'static str,
        source: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
        entry_point: &'static str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        (layout, pipeline)
    }

    fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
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

    fn bind<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
        wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }
    }

    pub(super) fn normalize_clip(
        gradient: &mut [f32],
        divisor: f32,
        max_norm: f32,
    ) -> Result<(), String> {
        let runtime = runtime()?;
        let runtime = runtime
            .lock()
            .map_err(|_| "gradient GPU runtime lock is poisoned".to_string())?;
        let device = &runtime.device;
        let len = gradient.len();
        let blocks = len.div_ceil(WORKGROUP as usize);
        if blocks > device.limits().max_compute_workgroups_per_dimension as usize {
            return Err("gradient reduction exceeds the GPU dispatch limit".into());
        }
        let grad_bytes = (len as u64)
            .checked_mul(4)
            .ok_or("gradient buffer size overflow")?;
        let partial_bytes = (blocks as u64)
            .checked_mul(4)
            .ok_or("gradient partial buffer size overflow")?;
        let max_binding = device.limits().max_storage_buffer_binding_size as u64;
        for (label, bytes) in [("gradient", grad_bytes), ("partials", partial_bytes)] {
            if bytes > max_binding || bytes > device.limits().max_buffer_size {
                return Err(format!("gradient {label} buffer exceeds device limits"));
            }
        }
        let params = Params {
            len: len as u32,
            blocks: blocks as u32,
            divisor,
            max_norm,
            pad: [0; 4],
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gradient-norm-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let gradient_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gradient-norm-input-output"),
            contents: bytemuck::cast_slice(gradient),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let partial_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gradient-norm-partials"),
            size: partial_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scale_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gradient-norm-scale"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gradient-norm-readback"),
            size: grad_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let partial_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gradient-partial-bind-group"),
            layout: &runtime.partial_layout,
            entries: &[
                bind(0, &params_buffer),
                bind(1, &gradient_buffer),
                bind(2, &partial_buffer),
            ],
        });
        let scale_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gradient-scale-bind-group"),
            layout: &runtime.scale_layout,
            entries: &[
                bind(0, &params_buffer),
                bind(1, &partial_buffer),
                bind(2, &scale_buffer),
            ],
        });
        let apply_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gradient-apply-bind-group"),
            layout: &runtime.apply_layout,
            entries: &[
                bind(0, &params_buffer),
                bind(1, &scale_buffer),
                bind(2, &gradient_buffer),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gradient-normalize-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gradient-partial-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.partial_pipeline);
            pass.set_bind_group(0, &partial_group, &[]);
            pass.dispatch_workgroups(blocks as u32, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gradient-scale-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.scale_pipeline);
            pass.set_bind_group(0, &scale_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gradient-apply-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.apply_pipeline);
            pass.set_bind_group(0, &apply_group, &[]);
            pass.dispatch_workgroups((len as u32).div_ceil(WORKGROUP), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&gradient_buffer, 0, &readback, 0, grad_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        runtime.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("gradient GPU validation failed: {error}"));
        }
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|error| format!("gradient readback callback failed: {error}"))?
            .map_err(|error| format!("gradient readback mapping failed: {error}"))?;
        let mapped = readback.slice(..).get_mapped_range();
        let values: Vec<f32> = bytemuck::try_cast_slice(&mapped)
            .map_err(|error| format!("gradient readback data is invalid: {error}"))?
            .to_vec();
        drop(mapped);
        readback.unmap();
        if values.iter().any(|value| !value.is_finite()) {
            return Err("gradient GPU produced non-finite values".into());
        }
        gradient.copy_from_slice(&values);
        Ok(())
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const PARTIAL_WGSL: &str = r#"
struct Params { len:u32, blocks:u32, divisor:f32, max_norm:f32, pad:vec4<u32> };
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> grad:array<f32>;
@group(0) @binding(2) var<storage,read_write> partial:array<f32>;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn partial_squares(@builtin(global_invocation_id) gid:vec3<u32>,
                   @builtin(workgroup_id) wid:vec3<u32>,
                   @builtin(local_invocation_index) lid:u32) {
  var value=0.0;
  if(gid.x<P.len){let averaged=grad[gid.x]/P.divisor; value=averaged*averaged;}
  sums[lid]=value;
  workgroupBarrier();
  var stride=32u;
  loop { if(stride==0u){break;} if(lid<stride){sums[lid]+=sums[lid+stride];}
    workgroupBarrier(); stride=stride/2u; }
  if(lid==0u){partial[wid.x]=sums[0];}
}
"#;

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const SCALE_WGSL: &str = r#"
struct Params { len:u32, blocks:u32, divisor:f32, max_norm:f32, pad:vec4<u32> };
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> partial:array<f32>;
@group(0) @binding(2) var<storage,read_write> factor:array<f32>;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn global_scale(@builtin(local_invocation_index) lid:u32) {
  var value=0.0; var i=lid;
  loop { if(i>=P.blocks){break;} value+=partial[i]; i+=64u; }
  sums[lid]=value; workgroupBarrier();
  var stride=32u;
  loop { if(stride==0u){break;} if(lid<stride){sums[lid]+=sums[lid+stride];}
    workgroupBarrier(); stride=stride/2u; }
  if(lid==0u){let norm=sqrt(sums[0]); var scale=1.0;
    if(norm>P.max_norm && norm>0.0){scale=P.max_norm/norm;} factor[0]=scale;}
}
"#;

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const APPLY_WGSL: &str = r#"
struct Params { len:u32, blocks:u32, divisor:f32, max_norm:f32, pad:vec4<u32> };
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> factor:array<f32>;
@group(0) @binding(2) var<storage,read_write> grad:array<f32>;
@compute @workgroup_size(64)
fn apply_scale(@builtin(global_invocation_id) gid:vec3<u32>) {
  let i=gid.x; if(i>=P.len){return;} grad[i]=(grad[i]/P.divisor)*factor[0];
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn expected(mut values: Vec<f32>, divisor: f32, max_norm: f32) -> Vec<f32> {
        cpu_normalize_clip_gradient(&mut values, divisor, max_norm).unwrap();
        values
    }

    #[test]
    fn cpu_average_and_global_clip_match_training_equation() {
        let mut values = vec![3.0, 4.0, 0.0];
        cpu_normalize_clip_gradient(&mut values, 2.0, 1.0).unwrap();
        assert_eq!(values, vec![0.6, 0.8, 0.0]);
        let mut small = vec![0.1, 0.2, 0.2];
        cpu_normalize_clip_gradient(&mut small, 2.0, 5.0).unwrap();
        assert_eq!(small, vec![0.05, 0.1, 0.1]);
    }

    #[test]
    fn rejects_invalid_gradient_controls() {
        assert!(cpu_normalize_clip_gradient(&mut [], 1.0, 5.0).is_err());
        assert!(cpu_normalize_clip_gradient(&mut [1.0], 0.0, 5.0).is_err());
        assert!(cpu_normalize_clip_gradient(&mut [1.0], 1.0, f32::NAN).is_err());
        assert!(cpu_normalize_clip_gradient(&mut [f32::NAN], 1.0, 5.0).is_err());
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn normalization_shaders_validate_with_naga() {
        for source in [PARTIAL_WGSL, SCALE_WGSL, APPLY_WGSL] {
            let module = naga::front::wgsl::parse_str(source).expect("WGSL parse");
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&module).expect("WGSL validation");
        }
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_average_and_clip_matches_cpu_when_adapter_is_available() {
        let original: Vec<f32> = (0..257)
            .map(|index| (index as f32 - 100.0) / 19.0)
            .collect();
        let mut actual = original.clone();
        let expected = expected(original, 5.0, 3.5);
        match try_normalize_clip_gradient_cached(&mut actual, 5.0, 3.5) {
            Ok(()) => {
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!((actual - expected).abs() < 2.0e-5, "{actual} != {expected}");
                }
            }
            Err(error) => eprintln!("skipping GPU gradient parity: {error}"),
        }
    }
}
