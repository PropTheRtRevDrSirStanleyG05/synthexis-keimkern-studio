//! Backward reference for one active KeimKern ROSA + SuLoRA local step.
//!
//! `cpu_backward` mirrors `keimkern.rs`'s COMP_ROSA_SULORA branch. The optional
//! WebGPU path is deliberately limited to the router softmax Jacobian-vector
//! product; the remaining basis contractions and gradient accumulation stay on
//! CPU. `used_webgpu_dispatch` therefore marks that operation only.

use crate::keimkern::basis_trit;
use std::sync::{Mutex, OnceLock};

pub const ROSA_CHANNELS: usize = 16;
pub const ROSA_PATTERNS: usize = 16;
pub const ROSA_CODE_DIM: usize = 8;
pub const SULORA_DIM: usize = 32;
pub const SULORA_EXPERTS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Inputs<'a> {
    pub hidden: usize,
    pub seed: u64,
    /// Chosen cached ROSA pattern for each of 16 channels.
    pub patterns: &'a [usize],
    pub dout: &'a [f32],
    /// Cached softmax router probabilities (not logits).
    pub router_weights: &'a [f32],
    pub sulora_z: &'a [f32],
    /// Cached component input, used by the router projection's matrix gradient.
    pub projection_input: &'a [f32],
    /// Trainable parameter storage in [channel][pattern][code] order.
    pub rosa_codes: &'a [f32],
    /// Trainable [expert][dimension] SuLoRA weights.
    pub sulora_weights: &'a [f32],
    /// Cached router projection matrix in [expert][hidden] order.
    pub router_matrix: &'a [f32],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gradients {
    /// Full ROSA code gradient storage; unselected pattern entries are zero.
    pub rosa_codes: Vec<f32>,
    pub sulora_weights: Vec<f32>,
    pub router_logits: Vec<f32>,
    /// Gradient for [expert][hidden] router projection matrix.
    pub router_matrix: Vec<f32>,
    /// Gradient with respect to cached component input.
    pub d_input: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BackwardResult {
    pub gradients: Gradients,
    /// True iff the router softmax Jacobian-vector product was actually run on WebGPU.
    /// The rest of this backward operation is always CPU in this module.
    pub used_webgpu_dispatch: bool,
}

fn validate(i: &Inputs<'_>) -> Result<(), String> {
    if i.hidden == 0 || i.hidden > u32::MAX as usize {
        return Err("ROSA/SuLoRA backward hidden width must be positive and fit u32".into());
    }
    let checks = [
        ("patterns", i.patterns.len(), ROSA_CHANNELS),
        ("dout", i.dout.len(), i.hidden),
        ("router weights", i.router_weights.len(), SULORA_EXPERTS),
        ("SuLoRA z", i.sulora_z.len(), SULORA_DIM),
        ("projection input", i.projection_input.len(), i.hidden),
        (
            "ROSA codes",
            i.rosa_codes.len(),
            ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM,
        ),
        (
            "SuLoRA weights",
            i.sulora_weights.len(),
            SULORA_EXPERTS * SULORA_DIM,
        ),
        (
            "router matrix",
            i.router_matrix.len(),
            SULORA_EXPERTS * i.hidden,
        ),
    ];
    for (name, got, expected) in checks {
        if got != expected {
            return Err(format!(
                "{name} length mismatch: expected {expected}, got {got}"
            ));
        }
    }
    if i.patterns.iter().any(|&p| p >= ROSA_PATTERNS) {
        return Err("ROSA pattern index out of range".into());
    }
    if i.dout
        .iter()
        .chain(i.router_weights)
        .chain(i.sulora_z)
        .chain(i.projection_input)
        .chain(i.rosa_codes)
        .chain(i.sulora_weights)
        .chain(i.router_matrix)
        .any(|x| !x.is_finite())
    {
        return Err("ROSA/SuLoRA backward inputs must be finite".into());
    }
    if i.router_weights.iter().any(|&x| x < 0.0) {
        return Err("router weights must be nonnegative softmax probabilities".into());
    }
    let sum: f64 = i.router_weights.iter().map(|&x| x as f64).sum();
    if (sum - 1.0).abs() > 1.0e-3 {
        return Err("router weights must sum to one".into());
    }
    Ok(())
}

/// Exact CPU oracle for the active local backward branch at keimkern.rs:3438-3512.
pub fn cpu_backward(i: &Inputs<'_>) -> Result<Gradients, String> {
    validate(i)?;
    let h = i.hidden;
    let mut code_grads = vec![0.0; i.rosa_codes.len()];
    let mut sulora_grads = vec![0.0; i.sulora_weights.len()];
    let mut dinput = vec![0.0; h];
    let mut dy = vec![0.0; SULORA_DIM];
    let mut ds = vec![0.0; SULORA_DIM];
    let mut dz = vec![0.0; SULORA_DIM];
    for ch in 0..ROSA_CHANNELS {
        let pat = i.patterns[ch];
        for m in 0..ROSA_CODE_DIM {
            let idx = (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM + m;
            let mut acc = 0.0f32;
            for c in 0..h {
                acc += i.dout[c] * 0.1 * basis_trit(i.seed ^ 0x205a, idx, 0, c);
            }
            code_grads[idx] += acc;
        }
    }
    for m in 0..SULORA_DIM {
        let mut acc = 0.0f32;
        for c in 0..h {
            acc += i.dout[c] * basis_trit(i.seed ^ 0x501a, m, 0, c);
        }
        dy[m] = acc / (SULORA_DIM as f32).sqrt();
    }
    for m in 0..SULORA_DIM {
        let mut sm = 0.0f32;
        for ex in 0..SULORA_EXPERTS {
            sm += i.router_weights[ex] * i.sulora_weights[ex * SULORA_DIM + m];
        }
        ds[m] = dy[m] * i.sulora_z[m];
        dz[m] = dy[m] * sm;
    }
    let mut dw_router = vec![0.0f32; SULORA_EXPERTS];
    let mut router_grads = vec![0.0f32; SULORA_EXPERTS];
    let mut matrix_grads = vec![0.0f32; SULORA_EXPERTS * h];
    for ex in 0..SULORA_EXPERTS {
        for m in 0..SULORA_DIM {
            let idx = ex * SULORA_DIM + m;
            sulora_grads[idx] += i.router_weights[ex] * ds[m];
            dw_router[ex] += ds[m] * i.sulora_weights[idx];
        }
    }
    let dot: f32 = dw_router
        .iter()
        .zip(i.router_weights)
        .map(|(a, b)| a * b)
        .sum();
    for ex in 0..SULORA_EXPERTS {
        router_grads[ex] = i.router_weights[ex] * (dw_router[ex] - dot);
        for c in 0..h {
            matrix_grads[ex * h + c] = router_grads[ex] * i.projection_input[c];
        }
        for c in 0..h {
            dinput[c] += i.router_matrix[ex * h + c] * router_grads[ex];
        }
    }
    for c in 0..h {
        let mut acc = 0.0f32;
        for m in 0..SULORA_DIM {
            acc += basis_trit(i.seed ^ 0x501a, m, 0, c) * dz[m];
        }
        dinput[c] += acc / (h as f32).sqrt();
    }
    Ok(Gradients {
        rosa_codes: code_grads,
        sulora_weights: sulora_grads,
        router_logits: router_grads,
        router_matrix: matrix_grads,
        d_input: dinput,
    })
}

/// Exact backward with optional GPU router softmax derivative; CPU fallback on any GPU failure.
pub fn backward_with_fallback(i: &Inputs<'_>, prefer_gpu: bool) -> Result<BackwardResult, String> {
    let mut gradients = cpu_backward(i)?;
    if prefer_gpu {
        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        if let Ok(dlogits) = gpu::try_softmax_vjp(i.router_weights, &router_pre_softmax(i)?) {
            // Keep CPU-computed matrix/input gradients consistent with dispatched dlogits.
            let old = gradients.router_logits.clone();
            for ex in 0..SULORA_EXPERTS {
                let delta = dlogits[ex] - old[ex];
                for c in 0..i.hidden {
                    gradients.router_matrix[ex * i.hidden + c] += delta * i.projection_input[c];
                    gradients.d_input[c] += delta * i.router_matrix[ex * i.hidden + c];
                }
            }
            gradients.router_logits = dlogits;
            return Ok(BackwardResult {
                gradients,
                used_webgpu_dispatch: true,
            });
        }
    }
    Ok(BackwardResult {
        gradients,
        used_webgpu_dispatch: false,
    })
}

fn router_pre_softmax(i: &Inputs<'_>) -> Result<Vec<f32>, String> {
    let mut ds = [0.0f32; SULORA_DIM];
    let mut dy = [0.0f32; SULORA_DIM];
    for m in 0..SULORA_DIM {
        for c in 0..i.hidden {
            dy[m] += i.dout[c] * basis_trit(i.seed ^ 0x501a, m, 0, c);
        }
        dy[m] /= (SULORA_DIM as f32).sqrt();
        ds[m] = dy[m] * i.sulora_z[m];
    }
    let mut v = vec![0.0; SULORA_EXPERTS];
    for ex in 0..SULORA_EXPERTS {
        for m in 0..SULORA_DIM {
            v[ex] += ds[m] * i.sulora_weights[ex * SULORA_DIM + m];
        }
    }
    Ok(v)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use wgpu::util::DeviceExt;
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
                    .ok_or("no adapter for ROSA/SuLoRA router backward")?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|e| format!("router backward device: {e}"))?;
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rosa-sulora-router-backward"),
                    source: wgpu::ShaderSource::Wgsl(WGSL.into()),
                });
                let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("router-backward-layout"),
                    entries: &[
                        entry(0, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("router-backward-pipeline-layout"),
                    bind_group_layouts: &[&layout],
                    push_constant_ranges: &[],
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("router-softmax-vjp"),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("softmax_vjp"),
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
    pub(super) fn try_softmax_vjp(weights: &[f32], upstream: &[f32]) -> Result<Vec<f32>, String> {
        let guard = runtime()?
            .lock()
            .map_err(|_| "router GPU runtime lock poisoned")?;
        let d = &guard.device;
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("router-vjp-input"),
            contents: bytemuck::cast_slice(weights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let up = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("router-vjp-upstream"),
            contents: bytemuck::cast_slice(upstream),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("router-vjp-output"),
            size: (SULORA_EXPERTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("router-vjp-readback"),
            size: (SULORA_EXPERTS * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("router-vjp-bind-group"),
            layout: &guard.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: up.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("router-vjp-encoder"),
        });
        {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("router-vjp-pass"),
                timestamp_writes: None,
            });
            p.set_pipeline(&guard.pipeline);
            p.set_bind_group(0, &group, &[]);
            p.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &read, 0, 32);
        guard.queue.submit(Some(enc.finish()));
        let _ = d.poll(wgpu::Maintain::Wait);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = d.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = read.slice(..).get_mapped_range();
        let result = bytemuck::try_cast_slice::<u8, f32>(&mapped)
            .map_err(|e| e.to_string())?
            .to_vec();
        drop(mapped);
        read.unmap();
        if result.iter().any(|x| !x.is_finite()) {
            return Err("router GPU VJP nonfinite".into());
        }
        Ok(result)
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const WGSL: &str = r#"
@group(0) @binding(0) var<storage,read> weights:array<f32>;
@group(0) @binding(1) var<storage,read> upstream:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@compute @workgroup_size(8)
fn softmax_vjp(@builtin(global_invocation_id) id:vec3<u32>){let r=id.x;if(r>=8u){return;}var dot=0.0;for(var j=0u;j<8u;j++){dot+=weights[j]*upstream[j];}output[r]=weights[r]*(upstream[r]-dot);}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> (Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = 37;
        let patterns = (0..16).map(|x| x % 16).collect::<Vec<usize>>();
        let dout = (0..h).map(|x| (x as f32 - 8.0) * 0.03).collect();
        let weights = vec![0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.14, 0.18];
        let z = (0..32).map(|x| x as f32 * 0.02 - 0.1).collect();
        let inp = (0..h).map(|x| x as f32 * 0.01).collect();
        let codes = (0..2048).map(|x| x as f32 * 0.0001).collect();
        (patterns, dout, weights, z, inp, codes)
    }
    fn fixture<'a>(
        v: &'a (Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
        sulora: &'a [f32],
        matrix: &'a [f32],
    ) -> Inputs<'a> {
        Inputs {
            hidden: v.4.len(),
            seed: 123,
            patterns: &v.0,
            dout: &v.1,
            router_weights: &v.2,
            sulora_z: &v.3,
            projection_input: &v.4,
            rosa_codes: &v.5,
            sulora_weights: sulora,
            router_matrix: matrix,
        }
    }
    #[test]
    fn cpu_equations_and_validation() {
        let v = sample();
        let s = vec![0.02; 256];
        let m = vec![0.03; 8 * 37];
        let g = cpu_backward(&fixture(&v, &s, &m)).unwrap();
        assert_eq!(g.rosa_codes.len(), 2048);
        assert_eq!(g.d_input.len(), 37);
        assert!(g.router_logits.iter().sum::<f32>().abs() < 1e-6);
        let bad = Inputs {
            patterns: &v.0[..15],
            ..fixture(&v, &s, &m)
        };
        assert!(cpu_backward(&bad).is_err());
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn shader_parses_and_validates() {
        let m = naga::front::wgsl::parse_str(WGSL).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap();
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn router_adapter_parity() {
        let v = sample();
        let s = vec![0.02; 256];
        let m = vec![0.03; 8 * 37];
        let i = fixture(&v, &s, &m);
        let upstream = router_pre_softmax(&i).unwrap();
        let cpu: Vec<f32> = (0..8)
            .map(|r| {
                i.router_weights[r]
                    * (upstream[r]
                        - i.router_weights
                            .iter()
                            .zip(&upstream)
                            .map(|(a, b)| a * b)
                            .sum::<f32>())
            })
            .collect();
        let gpu = match gpu::try_softmax_vjp(i.router_weights, &upstream) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("skipping router adapter parity: {e}");
                return;
            }
        };
        for (a, b) in gpu.iter().zip(cpu) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }
}
