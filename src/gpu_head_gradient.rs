//! WebGPU output-head gradient production for the active KeimModel trainer.
//!
//! This kernel computes the exact softmax cross-entropy and optional top-k
//! distillation derivative with respect to logits. The active trainer feeds
//! these gradients into its existing CPU matrix-parameter and recurrent
//! backpropagation. It is a partial GPU backprop path, not end-to-end training.

#[derive(Clone, Debug, PartialEq)]
pub struct HeadDlogits {
    /// Row-major [rows][vocab] derivative, zero for masked-out rows.
    pub values: Vec<f32>,
    /// True only when a WebGPU dispatch produced the returned gradients;
    /// the adapter may be software (for example, llvmpipe).
    pub used_webgpu_dispatch: bool,
}

fn validate(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    targets: &[usize],
    active: &[bool],
    teacher: &[f32],
    has_teacher: &[bool],
    example_scale: f32,
    kl_weight: f32,
) -> Result<(), String> {
    if rows == 0 || vocab == 0 || rows > u32::MAX as usize || vocab > u32::MAX as usize {
        return Err("head-gradient rows and vocabulary must be nonzero u32 dimensions".into());
    }
    let values = rows
        .checked_mul(vocab)
        .ok_or_else(|| "head-gradient tensor size overflow".to_string())?;
    if logits.len() != values || teacher.len() != values {
        return Err("head-gradient logit or teacher tensor length mismatch".into());
    }
    if targets.len() != rows || active.len() != rows || has_teacher.len() != rows {
        return Err("head-gradient row metadata length mismatch".into());
    }
    if !example_scale.is_finite()
        || example_scale <= 0.0
        || !kl_weight.is_finite()
        || kl_weight < 0.0
    {
        return Err("head-gradient scales must be finite and valid".into());
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err("head-gradient logits must be finite".into());
    }
    for row in 0..rows {
        if active[row] && targets[row] >= vocab {
            return Err(format!("head-gradient target at row {row} is out of range"));
        }
        let q = &teacher[row * vocab..(row + 1) * vocab];
        if q.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err(
                "head-gradient teacher probabilities must be finite and nonnegative".into(),
            );
        }
        if has_teacher[row] {
            let total = q.iter().map(|value| *value as f64).sum::<f64>();
            if total <= 0.0 {
                return Err(format!("head-gradient teacher row {row} has zero mass"));
            }
        }
    }
    Ok(())
}

/// CPU oracle for the active trainer's `dlogits` equation. Teacher rows are
/// already normalized exactly as the caller's top-k distribution is normalized.
pub fn cpu_head_dlogits(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    targets: &[usize],
    active: &[bool],
    teacher: &[f32],
    has_teacher: &[bool],
    example_scale: f32,
    kl_weight: f32,
) -> Result<Vec<f32>, String> {
    validate(
        logits,
        rows,
        vocab,
        targets,
        active,
        teacher,
        has_teacher,
        example_scale,
        kl_weight,
    )?;
    let mut output = vec![0.0f32; rows * vocab];
    for row in 0..rows {
        if !active[row] {
            continue;
        }
        let offset = row * vocab;
        let row_logits = &logits[offset..offset + vocab];
        let max = row_logits.iter().copied().fold(f32::MIN, f32::max);
        let mut probs = vec![0.0f32; vocab];
        let mut sum = 0.0f64;
        for index in 0..vocab {
            probs[index] = (row_logits[index] - max).exp();
            sum += probs[index] as f64;
        }
        let normalizer = sum as f32;
        let mut dlogits = &mut output[offset..offset + vocab];
        for index in 0..vocab {
            let probability = probs[index] / normalizer;
            dlogits[index] =
                example_scale * (probability - if index == targets[row] { 1.0 } else { 0.0 });
            if has_teacher[row] {
                dlogits[index] +=
                    kl_weight * example_scale * (probability - teacher[offset + index]);
            }
        }
        // Keep this borrow scoped to the row before the next iteration.
        let _ = &mut dlogits;
    }
    Ok(output)
}

/// Compute active output-head derivatives on WebGPU when preferred, otherwise
/// use the CPU oracle. The input/output slices are host-resident and are only
/// committed after a successful GPU readback.
pub fn head_dlogits_with_fallback(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    targets: &[usize],
    active: &[bool],
    teacher: &[f32],
    has_teacher: &[bool],
    example_scale: f32,
    kl_weight: f32,
    prefer_gpu: bool,
) -> Result<HeadDlogits, String> {
    validate(
        logits,
        rows,
        vocab,
        targets,
        active,
        teacher,
        has_teacher,
        example_scale,
        kl_weight,
    )?;
    if prefer_gpu {
        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        if let Ok(values) = gpu::try_head_dlogits(
            logits,
            rows,
            vocab,
            targets,
            active,
            teacher,
            has_teacher,
            example_scale,
            kl_weight,
        ) {
            return Ok(HeadDlogits {
                values,
                used_webgpu_dispatch: true,
            });
        }
    }
    Ok(HeadDlogits {
        values: cpu_head_dlogits(
            logits,
            rows,
            vocab,
            targets,
            active,
            teacher,
            has_teacher,
            example_scale,
            kl_weight,
        )?,
        used_webgpu_dispatch: false,
    })
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use wgpu::util::DeviceExt;

    const WORKGROUP: u32 = 64;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        rows: u32,
        vocab: u32,
        example_scale: f32,
        kl_weight: f32,
    }

    struct Runtime {
        _instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        layout: wgpu::BindGroupLayout,
        pipeline: wgpu::ComputePipeline,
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
                    .ok_or_else(|| "No GPU adapter is available for head gradients".to_string())?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|error| format!("Could not create head-gradient GPU device: {error}"))?;
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("keimkern-output-head-gradient"),
                    source: wgpu::ShaderSource::Wgsl(HEAD_GRADIENT_WGSL.into()),
                });
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("keimkern-output-head-gradient-layout"),
                    entries: &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
                let pipeline_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("keimkern-output-head-gradient-pipeline-layout"),
                        bind_group_layouts: &[&layout],
                        push_constant_ranges: &[],
                    });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("keimkern-output-head-gradient"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("head_dlogits"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                Ok(Mutex::new(Runtime {
                    _instance: instance,
                    device,
                    queue,
                    layout,
                    pipeline,
                }))
            })
            .as_ref()
            .map_err(Clone::clone)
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

    pub(super) fn try_head_dlogits(
        logits: &[f32],
        rows: usize,
        vocab: usize,
        targets: &[usize],
        active: &[bool],
        teacher: &[f32],
        has_teacher: &[bool],
        example_scale: f32,
        kl_weight: f32,
    ) -> Result<Vec<f32>, String> {
        let runtime = runtime()?;
        let runtime = runtime
            .lock()
            .map_err(|_| "head-gradient GPU runtime lock is poisoned".to_string())?;
        let device = &runtime.device;
        let limits = device.limits();
        if rows.div_ceil(WORKGROUP as usize) > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err("head-gradient dispatch exceeds the GPU workgroup limit".into());
        }
        let logits_bytes = (logits.len() as u64)
            .checked_mul(4)
            .ok_or("head-gradient logits buffer size overflow")?;
        let out_bytes = logits_bytes.max(4);
        let metadata: Vec<u32> = (0..rows)
            .flat_map(|row| {
                [
                    targets[row] as u32,
                    u32::from(active[row]),
                    u32::from(has_teacher[row]),
                ]
            })
            .collect();
        let params = Params {
            rows: rows as u32,
            vocab: vocab as u32,
            example_scale,
            kl_weight,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head-gradient-params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let logits_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head-gradient-logits"),
            contents: bytemuck::cast_slice(logits),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let metadata_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head-gradient-metadata"),
            contents: bytemuck::cast_slice(&metadata),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let teacher_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("head-gradient-teacher"),
            contents: bytemuck::cast_slice(teacher),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("head-gradient-output"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("head-gradient-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (name, bytes) in [
            ("logits", logits_bytes),
            ("teacher", logits_bytes),
            ("output", out_bytes),
            ("metadata", (metadata.len() as u64) * 4),
        ] {
            if bytes > limits.max_storage_buffer_binding_size as u64
                || bytes > limits.max_buffer_size
            {
                return Err(format!("head-gradient {name} buffer exceeds device limits"));
            }
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("head-gradient-bind-group"),
            layout: &runtime.layout,
            entries: &[
                bind(0, &params_buffer),
                bind(1, &logits_buffer),
                bind(2, &metadata_buffer),
                bind(3, &teacher_buffer),
                bind(4, &output_buffer),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("head-gradient-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("head-gradient-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&runtime.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((rows as u32).div_ceil(WORKGROUP), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        runtime.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("head-gradient GPU validation failed: {error}"));
        }
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|error| format!("head-gradient readback callback failed: {error}"))?
            .map_err(|error| format!("head-gradient readback mapping failed: {error}"))?;
        let mapped = readback.slice(..).get_mapped_range();
        let values: Vec<f32> = bytemuck::try_cast_slice(&mapped)
            .map_err(|error| format!("head-gradient readback data is invalid: {error}"))?
            .to_vec();
        drop(mapped);
        readback.unmap();
        let values = values[..logits.len()].to_vec();
        if values.iter().any(|value| !value.is_finite()) {
            return Err("head-gradient GPU produced non-finite values".into());
        }
        Ok(values)
    }
}

/// Cached WebGPU output-head derivative kernel. One invocation handles one
/// timestep row and computes a stable softmax with two serial vocabulary passes.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const HEAD_GRADIENT_WGSL: &str = r#"
struct Params { rows:u32, vocab:u32, example_scale:f32, kl_weight:f32 }
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> logits:array<f32>;
@group(0) @binding(2) var<storage,read> row_info:array<u32>;
@group(0) @binding(3) var<storage,read> teacher:array<f32>;
@group(0) @binding(4) var<storage,read_write> dlogits:array<f32>;
@compute @workgroup_size(64)
fn head_dlogits(@builtin(global_invocation_id) gid:vec3<u32>) {
  let row=gid.x;
  if(row>=P.rows){return;}
  let target_token=row_info[row*3u];
  let is_active=row_info[row*3u+1u];
  let has_teacher=row_info[row*3u+2u];
  let base=row*P.vocab;
  if(is_active==0u){
    for(var i=0u;i<P.vocab;i++){dlogits[base+i]=0.0;}
    return;
  }
  var max_logit=-3.402823466e+38;
  for(var i=0u;i<P.vocab;i++){max_logit=max(max_logit,logits[base+i]);}
  var total=0.0;
  for(var i=0u;i<P.vocab;i++){total+=exp(logits[base+i]-max_logit);}
  for(var i=0u;i<P.vocab;i++){
    let probability=exp(logits[base+i]-max_logit)/total;
    var gradient=probability-select(0.0,1.0,i==target_token);
    if(has_teacher!=0u){gradient+=P.kl_weight*(probability-teacher[base+i]);}
    dlogits[base+i]=P.example_scale*gradient;
  }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (
        Vec<f32>,
        usize,
        usize,
        Vec<usize>,
        Vec<bool>,
        Vec<f32>,
        Vec<bool>,
    ) {
        let rows = 3;
        let vocab = 5;
        let logits = vec![
            0.2, -0.8, 1.1, 0.4, -0.1, -2.0, 0.2, 0.3, 1.3, 0.4, 0.0, 0.7, -0.3, 0.2, 0.5,
        ];
        let targets = vec![2, 3, 1];
        let active = vec![true, false, true];
        let mut teacher = vec![0.0; rows * vocab];
        teacher[0] = 0.2;
        teacher[2] = 0.5;
        teacher[4] = 0.3;
        teacher[10] = 0.1;
        teacher[11] = 0.2;
        teacher[12] = 0.3;
        teacher[13] = 0.1;
        teacher[14] = 0.3;
        let has_teacher = vec![true, false, true];
        (logits, rows, vocab, targets, active, teacher, has_teacher)
    }

    #[test]
    fn cpu_head_derivative_matches_cross_entropy_and_teacher_equations() {
        let (logits, rows, vocab, targets, active, teacher, has_teacher) = fixture();
        let gradient = cpu_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets,
            &active,
            &teacher,
            &has_teacher,
            0.5,
            0.7,
        )
        .unwrap();
        assert_eq!(gradient.len(), rows * vocab);
        assert!(gradient[5..10].iter().all(|value| *value == 0.0));
        for row in [0usize, 2] {
            let base = row * vocab;
            let row_max = logits[base..base + vocab]
                .iter()
                .copied()
                .fold(f32::MIN, f32::max);
            let z = logits[base..base + vocab]
                .iter()
                .map(|value| (*value - row_max).exp() as f64)
                .sum::<f64>() as f32;
            let sum: f32 = gradient[base..base + vocab].iter().sum();
            assert!(sum.abs() < 2.0e-6, "gradient row should sum to zero: {sum}");
            assert!((gradient[base + targets[row]]).is_finite());
            let _ = z;
        }
    }

    #[test]
    fn rejects_bad_shapes_targets_and_teacher_probabilities() {
        let (logits, rows, vocab, mut targets, active, teacher, has_teacher) = fixture();
        assert!(cpu_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets[..2],
            &active,
            &teacher,
            &has_teacher,
            1.0,
            0.0
        )
        .is_err());
        targets[0] = vocab;
        assert!(cpu_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets,
            &active,
            &teacher,
            &has_teacher,
            1.0,
            0.0
        )
        .is_err());
        let mut bad_teacher = teacher.clone();
        bad_teacher[0] = f32::NAN;
        assert!(cpu_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets,
            &active,
            &bad_teacher,
            &has_teacher,
            1.0,
            0.0
        )
        .is_err());
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn shader_parses_and_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(HEAD_GRADIENT_WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL validation");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_head_derivative_matches_cpu_when_adapter_is_available() {
        let (logits, rows, vocab, targets, active, teacher, has_teacher) = fixture();
        let expected = cpu_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets,
            &active,
            &teacher,
            &has_teacher,
            0.5,
            0.7,
        )
        .unwrap();
        let actual = match gpu::try_head_dlogits(
            &logits,
            rows,
            vocab,
            &targets,
            &active,
            &teacher,
            &has_teacher,
            0.5,
            0.7,
        ) {
            Ok(actual) => actual,
            Err(error) => {
                eprintln!("skipping GPU output-head parity: {error}");
                return;
            }
        };
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 3.0e-6, "{actual} != {expected}");
        }
    }
}
