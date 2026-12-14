//! Batched dense-layer reverse kernel for `Y = X W^T + b`.
//!
//! All tensors are row-major: `X [batch, in_dim]`, `W [out_dim, in_dim]`,
//! `dY [batch, out_dim]`, with gradients `dW [out_dim, in_dim]`,
//! `db [out_dim]`, and `dX [batch, in_dim]`. Sums are direct, ordered f32
//! accumulations; this module does not apply an optimizer or alter the objective.

#[derive(Clone, Debug, PartialEq)]
pub struct DenseBackward {
    /// Row-major `[out_dim, in_dim]` weight derivative.
    pub dw: Vec<f32>,
    /// `[out_dim]` bias derivative.
    pub db: Vec<f32>,
    /// Row-major `[batch, in_dim]` input derivative.
    pub dx: Vec<f32>,
    /// True only when an actual WebGPU compute dispatch produced these values.
    pub used_webgpu_dispatch: bool,
}

fn validate(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(usize, usize, usize), String> {
    if batch == 0
        || in_dim == 0
        || out_dim == 0
        || batch > u32::MAX as usize
        || in_dim > u32::MAX as usize
        || out_dim > u32::MAX as usize
    {
        return Err("dense-backward dimensions must be nonzero u32 values".into());
    }
    let x_len = batch
        .checked_mul(in_dim)
        .ok_or("dense-backward X size overflow")?;
    let w_len = out_dim
        .checked_mul(in_dim)
        .ok_or("dense-backward W size overflow")?;
    let dy_len = batch
        .checked_mul(out_dim)
        .ok_or("dense-backward dY size overflow")?;
    if x_len > u32::MAX as usize || w_len > u32::MAX as usize || dy_len > u32::MAX as usize {
        return Err("dense-backward tensor element count exceeds shader indexing range".into());
    }
    if x.len() != x_len || w.len() != w_len || dy.len() != dy_len {
        return Err(format!(
            "dense-backward shape/length mismatch: expected X={x_len}, W={w_len}, dY={dy_len}"
        ));
    }
    if x.iter().chain(w).chain(dy).any(|v| !v.is_finite()) {
        return Err("dense-backward inputs must contain only finite values".into());
    }
    Ok((x_len, w_len, dy_len))
}

/// CPU reference implementation. Each reduction accumulates in ascending index
/// order using f32, preserving the equations without clipping or normalization.
pub fn cpu_dense_backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<DenseBackward, String> {
    let (x_len, w_len, _) = validate(x, w, dy, batch, in_dim, out_dim)?;
    let mut dw = vec![0.0; w_len];
    let mut db = vec![0.0; out_dim];
    let mut dx = vec![0.0; x_len];
    for o in 0..out_dim {
        for b in 0..batch {
            db[o] += dy[b * out_dim + o];
        }
        for i in 0..in_dim {
            let mut sum = 0.0f32;
            for b in 0..batch {
                sum += dy[b * out_dim + o] * x[b * in_dim + i];
            }
            dw[o * in_dim + i] = sum;
        }
    }
    for b in 0..batch {
        for i in 0..in_dim {
            let mut sum = 0.0f32;
            for o in 0..out_dim {
                sum += w[o * in_dim + i] * dy[b * out_dim + o];
            }
            dx[b * in_dim + i] = sum;
        }
    }
    if dw.iter().chain(&db).chain(&dx).any(|v| !v.is_finite()) {
        return Err("dense-backward arithmetic produced a non-finite gradient".into());
    }
    Ok(DenseBackward {
        dw,
        db,
        dx,
        used_webgpu_dispatch: false,
    })
}

/// Attempt WebGPU when preferred; on any unavailable/failed GPU path, return
/// the validated CPU oracle. `used_webgpu_dispatch` identifies successful GPU
/// production rather than merely GPU availability.
pub fn dense_backward_with_fallback(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    prefer_gpu: bool,
) -> Result<DenseBackward, String> {
    validate(x, w, dy, batch, in_dim, out_dim)?;
    if prefer_gpu {
        #[cfg(all(feature = "gpu", not(target_os = "android")))]
        if let Ok(mut result) = gpu::try_dense_backward(x, w, dy, batch, in_dim, out_dim) {
            result.used_webgpu_dispatch = true;
            return Ok(result);
        }
    }
    cpu_dense_backward(x, w, dy, batch, in_dim, out_dim)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use wgpu::util::DeviceExt;

    const WG: u32 = 64;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        batch: u32,
        input: u32,
        output: u32,
        _pad: u32,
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
                    .ok_or_else(|| "No GPU adapter is available for dense backward".to_string())?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|e| format!("Could not create dense-backward GPU device: {e}"))?;
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("dense-backward"),
                    source: wgpu::ShaderSource::Wgsl(DENSE_BACKWARD_WGSL.into()),
                });
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("dense-backward-layout"),
                    entries: &[
                        entry(0, wgpu::BufferBindingType::Uniform),
                        entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                        entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                        entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                        entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("dense-backward-pipeline-layout"),
                    bind_group_layouts: &[&layout],
                    push_constant_ranges: &[],
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("dense-backward"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some("dense_backward"),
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
    fn bind(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }
    }
    fn bytes(len: usize, name: &str) -> Result<u64, String> {
        (len as u64)
            .checked_mul(4)
            .ok_or_else(|| format!("dense-backward {name} buffer byte size overflow"))
    }

    pub(super) fn try_dense_backward(
        x: &[f32],
        w: &[f32],
        dy: &[f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<DenseBackward, String> {
        let (x_len, w_len, dy_len) = validate(x, w, dy, batch, in_dim, out_dim)?;
        let rt = runtime()?
            .lock()
            .map_err(|_| "dense-backward GPU runtime lock is poisoned".to_string())?;
        let device = &rt.device;
        let dx_len = x_len;
        let db_len = out_dim;
        let max_len = x_len.max(w_len).max(db_len);
        let groups = (max_len as u64).div_ceil(WG as u64);
        let limits = device.limits();
        if groups > limits.max_compute_workgroups_per_dimension as u64 {
            return Err("dense-backward dispatch exceeds GPU workgroup limit".into());
        }
        let out_sizes = [
            bytes(w_len, "dW")?,
            bytes(db_len, "db")?,
            bytes(dx_len, "dX")?,
        ];
        let in_sizes = [bytes(x_len, "X")?, bytes(w_len, "W")?, bytes(dy_len, "dY")?];
        for (name, size) in ["X", "W", "dY"]
            .into_iter()
            .zip(in_sizes)
            .chain(["dW", "db", "dX"].into_iter().zip(out_sizes))
        {
            if size > limits.max_storage_buffer_binding_size as u64 || size > limits.max_buffer_size
            {
                return Err(format!(
                    "dense-backward {name} buffer exceeds GPU device limits"
                ));
            }
        }
        let p = Params {
            batch: batch as u32,
            input: in_dim as u32,
            output: out_dim as u32,
            _pad: 0,
        };
        let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dense-backward-params"),
            contents: bytemuck::bytes_of(&p),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let xb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dense-backward-X"),
            contents: bytemuck::cast_slice(x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let wb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dense-backward-W"),
            contents: bytemuck::cast_slice(w),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let yb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dense-backward-dY"),
            contents: bytemuck::cast_slice(dy),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mut outs = Vec::new();
        let mut reads = Vec::new();
        for (label, size) in [
            ("dW", out_sizes[0]),
            ("db", out_sizes[1]),
            ("dX", out_sizes[2]),
        ] {
            outs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            reads.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dense-backward-readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dense-backward-bind-group"),
            layout: &rt.layout,
            entries: &[
                bind(0, &pb),
                bind(1, &xb),
                bind(2, &wb),
                bind(3, &yb),
                bind(4, &outs[0]),
                bind(5, &outs[1]),
                bind(6, &outs[2]),
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dense-backward-encoder"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dense-backward-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&rt.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        for i in 0..3 {
            enc.copy_buffer_to_buffer(&outs[i], 0, &reads[i], 0, out_sizes[i]);
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        rt.queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("dense-backward GPU validation failed: {e}"));
        }
        let mut values = Vec::new();
        for i in 0..3 {
            let (tx, rx) = std::sync::mpsc::channel();
            reads[i].slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| format!("dense-backward readback callback failed: {e}"))?
                .map_err(|e| format!("dense-backward readback mapping failed: {e}"))?;
            let mapped = reads[i].slice(..).get_mapped_range();
            let v: Vec<f32> = bytemuck::try_cast_slice(&mapped)
                .map_err(|e| format!("dense-backward readback invalid: {e}"))?
                .to_vec();
            drop(mapped);
            reads[i].unmap();
            if v.iter().any(|x| !x.is_finite()) {
                return Err("dense-backward GPU produced non-finite gradients".into());
            }
            values.push(v);
        }
        Ok(DenseBackward {
            dw: values.remove(0),
            db: values.remove(0),
            dx: values.remove(0),
            used_webgpu_dispatch: true,
        })
    }
}

/// One invocation computes one element of each gradient tensor. Serial reductions
/// retain each equation's ascending reduction-index order.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const DENSE_BACKWARD_WGSL: &str = r#"
struct Params { batch:u32, input:u32, output:u32, _pad:u32 }
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> X:array<f32>;
@group(0) @binding(2) var<storage,read> W:array<f32>;
@group(0) @binding(3) var<storage,read> DY:array<f32>;
@group(0) @binding(4) var<storage,read_write> DW:array<f32>;
@group(0) @binding(5) var<storage,read_write> DB:array<f32>;
@group(0) @binding(6) var<storage,read_write> DX:array<f32>;
@compute @workgroup_size(64)
fn dense_backward(@builtin(global_invocation_id) gid:vec3<u32>) {
 let k=gid.x;
 let nw=P.output*P.input; let nx=P.batch*P.input;
 if(k<nw) {
   let o=k/P.input; let i=k%P.input; var s=0.0;
   for(var b=0u;b<P.batch;b++){s+=DY[b*P.output+o]*X[b*P.input+i];}
   DW[k]=s;
 }
 if(k<P.output) { var s=0.0; for(var b=0u;b<P.batch;b++){s+=DY[b*P.output+k];} DB[k]=s; }
 if(k<nx) {
   let b=k/P.input; let i=k%P.input; var s=0.0;
   for(var o=0u;o<P.output;o++){s+=W[o*P.input+i]*DY[b*P.output+o];}
   DX[k]=s;
 }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, usize) {
        (
            vec![0.2, -0.4, 0.7, 1.1, -0.3, 0.5],
            vec![0.6, -0.2, 0.3, 0.8, -0.5, 0.9],
            vec![0.3, -0.7, 0.4, -0.1],
            2,
            3,
            2,
        )
    }
    #[test]
    fn cpu_oracle_matches_explicit_equations_and_shapes() {
        let (x, w, dy, b, i, o) = fixture();
        let g = cpu_dense_backward(&x, &w, &dy, b, i, o).unwrap();
        assert_eq!(g.dw.len(), o * i);
        assert_eq!(g.db.len(), o);
        assert_eq!(g.dx.len(), b * i);
        for oo in 0..o {
            for ii in 0..i {
                let expected = (0..b)
                    .map(|bb| dy[bb * o + oo] * x[bb * i + ii])
                    .sum::<f32>();
                assert_eq!(g.dw[oo * i + ii], expected);
            }
            assert_eq!(g.db[oo], (0..b).map(|bb| dy[bb * o + oo]).sum::<f32>());
        }
        for bb in 0..b {
            for ii in 0..i {
                let expected = (0..o)
                    .map(|oo| w[oo * i + ii] * dy[bb * o + oo])
                    .sum::<f32>();
                assert_eq!(g.dx[bb * i + ii], expected);
            }
        }
        assert!(!g.used_webgpu_dispatch);
    }
    #[test]
    fn rejects_shapes_nonfinite_and_arithmetic_overflow() {
        let (x, w, dy, b, i, o) = fixture();
        assert!(cpu_dense_backward(&x[..x.len() - 1], &w, &dy, b, i, o).is_err());
        assert!(cpu_dense_backward(&x, &w, &dy, 0, i, o).is_err());
        let mut bad = x.clone();
        bad[0] = f32::NAN;
        assert!(cpu_dense_backward(&bad, &w, &dy, b, i, o).is_err());
        let mut huge = vec![f32::MAX; 2];
        let err = cpu_dense_backward(&huge, &[2.0], &[1.0, 1.0], 2, 1, 1);
        assert!(err.is_err());
        huge.clear();
    }
    #[test]
    fn fallback_reports_cpu_path_when_gpu_not_preferred() {
        let (x, w, dy, b, i, o) = fixture();
        let g = dense_backward_with_fallback(&x, &w, &dy, b, i, o, false).unwrap();
        assert!(!g.used_webgpu_dispatch);
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn shader_parses_and_validates_with_naga() {
        let m = naga::front::wgsl::parse_str(DENSE_BACKWARD_WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("WGSL validation");
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn adapter_gradients_match_cpu_with_tolerance() {
        let (x, w, dy, b, i, o) = fixture();
        let expected = cpu_dense_backward(&x, &w, &dy, b, i, o).unwrap();
        let actual = match gpu::try_dense_backward(&x, &w, &dy, b, i, o) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping dense-backward adapter parity: {e}");
                return;
            }
        };
        for (a, e) in actual
            .dw
            .iter()
            .chain(&actual.db)
            .chain(&actual.dx)
            .zip(expected.dw.iter().chain(&expected.db).chain(&expected.dx))
        {
            assert!((a - e).abs() <= 2.0e-6, "{a} != {e}");
        }
    }
}
