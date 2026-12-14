//! Local-step backward reference for COMP_STATE_MATRIX, COMP_TTT, and
//! COMP_GATED_DELTA, called by the active trainer with a CPU fallback.
//!
//! Inputs are one head of width `d`; `q`, `k`, `v`, and `dout` have length d,
//! and `s_prev` is row-major d*d. `decay`/`write` are post-sigmoid probabilities
//! (not logits); `eta` is the effective TTT step size, i.e. 0.25*sigmoid(logit).
//! Returned `ddecay` and `dwrite` are derivatives w.r.t. these probabilities;
//! `deta` is w.r.t. the effective eta, before the trainer's sigmoid chain rule.
//! No gradient is propagated through state from another timestep.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixRecurrenceKind {
    CompStateMatrix,
    CompTtt,
    CompGatedDelta,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatrixRecurrenceGrad {
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub ddecay: f32,
    pub dwrite: f32,
    pub deta: f32,
    /// True only when values came from a successful WebGPU dispatch.
    pub used_webgpu_dispatch: bool,
}

fn validate(
    kind: MatrixRecurrenceKind,
    d: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s: &[f32],
    decay: f32,
    write: f32,
    eta: f32,
    dout: &[f32],
) -> Result<(), String> {
    if d == 0 || d > u32::MAX as usize {
        return Err("matrix recurrence head dimension must be nonzero u32".into());
    }
    let matrix = d
        .checked_mul(d)
        .ok_or("matrix recurrence state size overflow")?;
    if q.len() != d || k.len() != d || v.len() != d || dout.len() != d || s.len() != matrix {
        return Err("matrix recurrence input shape mismatch".into());
    }
    if q.iter()
        .chain(k)
        .chain(v)
        .chain(s)
        .chain(dout)
        .any(|x| !x.is_finite())
        || !decay.is_finite()
        || !write.is_finite()
        || !eta.is_finite()
    {
        return Err("matrix recurrence inputs must be finite".into());
    }
    if !(0.0..=1.0).contains(&decay) || !(0.0..=1.0).contains(&write) {
        return Err("decay and write must be post-sigmoid values in [0,1]".into());
    }
    if kind == MatrixRecurrenceKind::CompTtt && !(0.0..=0.25).contains(&eta) {
        return Err("effective TTT eta must be in [0,0.25]".into());
    }
    Ok(())
}

/// CPU equation oracle matching the active local `batch_grad` branch.
pub fn cpu_matrix_recurrence_backward(
    kind: MatrixRecurrenceKind,
    d: usize,
    q_raw: &[f32],
    k_raw: &[f32],
    v: &[f32],
    s_prev: &[f32],
    decay: f32,
    write: f32,
    eta: f32,
    dout: &[f32],
) -> Result<MatrixRecurrenceGrad, String> {
    validate(kind, d, q_raw, k_raw, v, s_prev, decay, write, eta, dout)?;
    let a = 1.0 / (d as f32).sqrt();
    let (mut q, mut k) = (q_raw.to_vec(), k_raw.to_vec());
    let (mut qn, mut kn) = (1.0f32, 1.0f32);
    if kind == MatrixRecurrenceKind::CompGatedDelta {
        qn = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        kn = k.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut q {
            *x /= qn;
        }
        for x in &mut k {
            *x /= kn;
        }
    }
    let mut pred = vec![0.0; d];
    for i in 0..d {
        for j in 0..d {
            pred[i] += s_prev[i * d + j] * k[j];
        }
    }
    let denom = k.iter().map(|x| x * x).sum::<f32>() + 1.0;
    let mut s_new = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let upd = match kind {
                MatrixRecurrenceKind::CompStateMatrix => write * a * v[i] * k[j],
                MatrixRecurrenceKind::CompTtt => eta * (v[i] - pred[i]) * k[j] / denom,
                MatrixRecurrenceKind::CompGatedDelta => write * (v[i] - pred[i]) * k[j],
            };
            s_new[i * d + j] = decay * s_prev[i * d + j] + upd;
        }
    }
    let mut ds = vec![0.0; d * d];
    let mut dq_h = vec![0.0; d];
    let mut ddecay = 0.0;
    for i in 0..d {
        for j in 0..d {
            ds[i * d + j] = a * dout[i] * q[j];
            ddecay += ds[i * d + j] * s_prev[i * d + j];
            dq_h[j] += a * s_new[i * d + j] * dout[i];
        }
    }
    let err: Vec<f32> = (0..d).map(|i| v[i] - pred[i]).collect();
    let mut ds_err = vec![0.0; d];
    let mut ds_k = vec![0.0; d];
    let mut ds_v = vec![0.0; d];
    for j in 0..d {
        for i in 0..d {
            ds_err[j] += ds[i * d + j] * err[i];
            ds_v[j] += ds[i * d + j] * v[i];
        }
    }
    for i in 0..d {
        for j in 0..d {
            ds_k[i] += ds[i * d + j] * k[j];
        }
    }
    let outer_err = (0..d).map(|i| ds_k[i] * err[i]).sum::<f32>();
    let outer_v = (0..d).map(|i| ds_k[i] * v[i]).sum::<f32>();
    let (mut dk, mut dv) = (vec![0.0; d], vec![0.0; d]);
    let (mut dwrite, mut deta) = (0.0, 0.0);
    match kind {
        MatrixRecurrenceKind::CompStateMatrix => {
            dwrite = a * outer_v;
            for i in 0..d {
                dv[i] = write * a * ds_k[i];
                dk[i] = write * a * ds_v[i];
            }
        }
        MatrixRecurrenceKind::CompTtt => {
            deta = outer_err / denom;
            for i in 0..d {
                dv[i] = eta / denom * ds_k[i];
            }
            let derr: Vec<f32> = ds_k.iter().map(|x| eta / denom * x).collect();
            for j in 0..d {
                let acc = (0..d).map(|i| s_prev[i * d + j] * derr[i]).sum::<f32>();
                dk[j] =
                    eta / denom * ds_err[j] - eta * outer_err / (denom * denom) * 2.0 * k[j] - acc;
            }
        }
        MatrixRecurrenceKind::CompGatedDelta => {
            dwrite = outer_err;
            for i in 0..d {
                dv[i] = write * ds_k[i];
            }
            let derr: Vec<f32> = ds_k.iter().map(|x| write * x).collect();
            for j in 0..d {
                let acc = (0..d).map(|i| s_prev[i * d + j] * derr[i]).sum::<f32>();
                dk[j] = write * ds_err[j] - acc;
            }
        }
    }
    let (mut dq, mut dk_out) = (dq_h, dk);
    if kind == MatrixRecurrenceKind::CompGatedDelta {
        let qdot = dq.iter().zip(&q).map(|(x, y)| x * y).sum::<f32>();
        let kdot = dk_out.iter().zip(&k).map(|(x, y)| x * y).sum::<f32>();
        for i in 0..d {
            dq[i] = (dq[i] - q[i] * qdot) / qn;
            dk_out[i] = (dk_out[i] - k[i] * kdot) / kn;
        }
    }
    Ok(MatrixRecurrenceGrad {
        dq,
        dk: dk_out,
        dv,
        ddecay,
        dwrite,
        deta,
        used_webgpu_dispatch: false,
    })
}

/// CPU fallback by default. With `prefer_gpu`, attempt the WGSL implementation
/// when compiled with feature `gpu`; on adapter/validation/readback failure the
/// CPU result is returned and the dispatch marker remains false.
pub fn matrix_recurrence_backward(
    kind: MatrixRecurrenceKind,
    d: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s_prev: &[f32],
    decay: f32,
    write: f32,
    eta: f32,
    dout: &[f32],
    prefer_gpu: bool,
) -> Result<MatrixRecurrenceGrad, String> {
    validate(kind, d, q, k, v, s_prev, decay, write, eta, dout)?;
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    if prefer_gpu {
        if let Ok(mut g) = gpu::attempt(kind, d, q, k, v, s_prev, decay, write, eta, dout) {
            g.used_webgpu_dispatch = true;
            return Ok(g);
        }
    }
    let _ = prefer_gpu;
    cpu_matrix_recurrence_backward(kind, d, q, k, v, s_prev, decay, write, eta, dout)
}

// The WGSL kernel deliberately evaluates one local head per invocation. Its GPU
// path is optional and uses the same inputs/outputs as the CPU oracle.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const MATRIX_RECURRENCE_WGSL: &str = r#"
struct P { d:u32, kind:u32, decay:f32, write:f32, eta:f32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> x:array<f32>; // q,k,v,S,dout concatenated
@group(0) @binding(2) var<storage,read_write> y:array<f32>; // dq,dk,dv,ddecay,dwrite,deta
@compute @workgroup_size(1) fn run(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x!=0u){return;} let d=p.d; let m=d*d; let qo=0u; let ko=d; let vo=2u*d; let so=3u*d; let oo=so+m;
 var qn=1.0; var kn=1.0;
 if(p.kind==2u){var q2=0.0;var k2=0.0;for(var i=0u;i<d;i++){q2+=x[qo+i]*x[qo+i];k2+=x[ko+i]*x[ko+i];}qn=max(sqrt(q2),1e-6);kn=max(sqrt(k2),1e-6);}
 var pred:array<f32,256>; var q:array<f32,256>; var k:array<f32,256>;
 var dq:array<f32,256>; var dk:array<f32,256>; var dv:array<f32,256>;
 var ds_k:array<f32,256>; var ds_err:array<f32,256>; var ds_v:array<f32,256>; var err:array<f32,256>;
 let a=inverseSqrt(f32(d)); var denom=1.0;
 for(var i=0u;i<d;i++){pred[i]=0.0;dq[i]=0.0;dk[i]=0.0;dv[i]=0.0;ds_k[i]=0.0;ds_err[i]=0.0;ds_v[i]=0.0;err[i]=0.0;}
 for(var j=0u;j<d;j++){q[j]=x[qo+j]/select(1.0,qn,p.kind==2u);k[j]=x[ko+j]/select(1.0,kn,p.kind==2u);denom+=k[j]*k[j];}
 for(var i=0u;i<d;i++){for(var j=0u;j<d;j++){pred[i]+=x[so+i*d+j]*k[j];}err[i]=x[vo+i]-pred[i];}
 var dc=0.0;var dw=0.0;var de=0.0;var outer_err=0.0;var outer_v=0.0;
 for(var i=0u;i<d;i++){for(var j=0u;j<d;j++){let ds=a*x[oo+i]*q[j];dc+=ds*x[so+i*d+j];ds_k[i]+=ds*k[j];ds_err[j]+=ds*err[i];ds_v[j]+=ds*x[vo+i];}}
 for(var i=0u;i<d;i++){outer_err+=ds_k[i]*err[i];outer_v+=ds_k[i]*x[vo+i];}
 for(var j=0u;j<d;j++){var acc=0.0;for(var i=0u;i<d;i++){var u=0.0;if(p.kind==0u){u=p.write*a*x[vo+i]*k[j];}else if(p.kind==1u){u=p.eta*err[i]*k[j]/denom;}else{u=p.write*err[i]*k[j];}let snew=p.decay*x[so+i*d+j]+u;acc+=snew*x[oo+i];}dq[j]=a*acc;}
 if(p.kind==0u){dw=a*outer_v;for(var i=0u;i<d;i++){dv[i]=p.write*a*ds_k[i];}for(var j=0u;j<d;j++){dk[j]=p.write*a*ds_v[j];}}
 else if(p.kind==1u){de=outer_err/denom;for(var i=0u;i<d;i++){dv[i]=p.eta/denom*ds_k[i];}for(var j=0u;j<d;j++){var acc=0.0;for(var i=0u;i<d;i++){acc+=x[so+i*d+j]*(p.eta/denom*ds_k[i]);}dk[j]=p.eta/denom*ds_err[j]-p.eta*outer_err/(denom*denom)*2.0*k[j]-acc;}}
 else {dw=outer_err;for(var i=0u;i<d;i++){dv[i]=p.write*ds_k[i];}for(var j=0u;j<d;j++){var acc=0.0;for(var i=0u;i<d;i++){acc+=x[so+i*d+j]*(p.write*ds_k[i]);}dk[j]=p.write*ds_err[j]-acc;}}
 if(p.kind==2u){var qdot=0.0;var kdot=0.0;for(var i=0u;i<d;i++){qdot+=dq[i]*q[i];kdot+=dk[i]*k[i];}for(var i=0u;i<d;i++){dq[i]=(dq[i]-q[i]*qdot)/qn;dk[i]=(dk[i]-k[i]*kdot)/kn;}}
 for(var i=0u;i<d;i++){y[i]=dq[i];y[d+i]=dk[i];y[2u*d+i]=dv[i];}y[3u*d]=dc;y[3u*d+1u]=dw;y[3u*d+2u]=de;
}
"#;

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use wgpu::util::DeviceExt;
    struct R {
        _i: wgpu::Instance,
        d: wgpu::Device,
        q: wgpu::Queue,
        l: wgpu::BindGroupLayout,
        p: wgpu::ComputePipeline,
    }
    static RUNTIME: OnceLock<Result<Mutex<R>, String>> = OnceLock::new();
    fn rt() -> Result<&'static Mutex<R>, String> {
        RUNTIME
            .get_or_init(|| {
                let i = wgpu::Instance::default();
                let a = pollster::block_on(i.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                }))
                .ok_or("no WebGPU adapter")?;
                let (d, q) =
                    pollster::block_on(a.request_device(&wgpu::DeviceDescriptor::default(), None))
                        .map_err(|e| e.to_string())?;
                let sh = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("matrix-recurrence"),
                    source: wgpu::ShaderSource::Wgsl(MATRIX_RECURRENCE_WGSL.into()),
                });
                let l = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        ent(0, wgpu::BufferBindingType::Uniform),
                        ent(1, wgpu::BufferBindingType::Storage { read_only: true }),
                        ent(2, wgpu::BufferBindingType::Storage { read_only: false }),
                    ],
                });
                let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[&l],
                    push_constant_ranges: &[],
                });
                let p = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&pl),
                    module: &sh,
                    entry_point: Some("run"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                Ok(Mutex::new(R { _i: i, d, q, l, p }))
            })
            .as_ref()
            .map_err(Clone::clone)
    }
    fn ent(b: u32, t: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: t,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    pub(super) fn attempt(
        kind: MatrixRecurrenceKind,
        d: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s: &[f32],
        decay: f32,
        write: f32,
        eta: f32,
        dout: &[f32],
    ) -> Result<MatrixRecurrenceGrad, String> {
        if d > 256 {
            return Err("WGSL fixed scratch capacity is 256".into());
        }
        let r = rt()?.lock().map_err(|_| "GPU lock poisoned")?;
        let mut x = Vec::new();
        x.extend_from_slice(q);
        x.extend_from_slice(k);
        x.extend_from_slice(v);
        x.extend_from_slice(s);
        x.extend_from_slice(dout);
        let out_len = 3 * d + 3;
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct P {
            d: u32,
            kind: u32,
            decay: f32,
            write: f32,
            eta: f32,
        }
        let p = P {
            d: d as u32,
            kind: match kind {
                MatrixRecurrenceKind::CompStateMatrix => 0,
                MatrixRecurrenceKind::CompTtt => 1,
                MatrixRecurrenceKind::CompGatedDelta => 2,
            },
            decay,
            write,
            eta,
        };
        let ub = r.d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&p),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let xb = r.d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&x),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ob = r.d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (out_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb = r.d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (out_len * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bg = r.d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &r.l,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ub.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: xb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ob.as_entire_binding(),
                },
            ],
        });
        let mut enc =
            r.d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&r.p);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &rb, 0, (out_len * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        r.q.submit(Some(enc.finish()));
        let _ = r.d.poll(wgpu::Maintain::Wait);
        rb.slice(..).map_async(wgpu::MapMode::Read, move |z| {
            let _ = tx.send(z);
        });
        let _ = r.d.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let m = rb.slice(..).get_mapped_range();
        let z: Vec<f32> = bytemuck::cast_slice(&m).to_vec();
        drop(m);
        rb.unmap();
        Ok(MatrixRecurrenceGrad {
            dq: z[..d].to_vec(),
            dk: z[d..2 * d].to_vec(),
            dv: z[2 * d..3 * d].to_vec(),
            ddecay: z[3 * d],
            dwrite: z[3 * d + 1],
            deta: z[3 * d + 2],
            used_webgpu_dispatch: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            3,
            vec![0.3, -0.5, 0.8],
            vec![-0.2, 0.7, 0.1],
            vec![0.4, -0.6, 0.2],
            vec![0.1, 0.2, -0.3, 0.4, -0.2, 0.5, 0.3, 0.1, -0.1],
            vec![-0.7, 0.2, 0.9],
        )
    }
    #[test]
    fn validates_shapes_and_finite_values() {
        let (d, q, k, v, s, o) = fixture();
        assert!(cpu_matrix_recurrence_backward(
            MatrixRecurrenceKind::CompTtt,
            d,
            &q,
            &k,
            &v,
            &s,
            0.8,
            0.3,
            0.1,
            &o
        )
        .is_ok());
        assert!(cpu_matrix_recurrence_backward(
            MatrixRecurrenceKind::CompTtt,
            d,
            &q[..2],
            &k,
            &v,
            &s,
            0.8,
            0.3,
            0.1,
            &o
        )
        .is_err());
    }
    #[test]
    fn all_branch_cpu_and_adapter_dispatch_parity() {
        let (d, q, k, v, s, o) = fixture();
        for kind in [
            MatrixRecurrenceKind::CompStateMatrix,
            MatrixRecurrenceKind::CompTtt,
            MatrixRecurrenceKind::CompGatedDelta,
        ] {
            let cpu = cpu_matrix_recurrence_backward(kind, d, &q, &k, &v, &s, 0.83, 0.37, 0.12, &o)
                .unwrap();
            #[cfg(all(feature = "gpu", not(target_os = "android")))]
            {
                let gpu = match gpu::attempt(kind, d, &q, &k, &v, &s, 0.83, 0.37, 0.12, &o) {
                    Ok(x) => x,
                    Err(e) => {
                        eprintln!("adapter parity skipped: {e}");
                        continue;
                    }
                };
                for (a, b) in gpu
                    .dq
                    .iter()
                    .chain(&gpu.dk)
                    .chain(&gpu.dv)
                    .chain([&gpu.ddecay, &gpu.dwrite, &gpu.deta])
                    .zip(cpu.dq.iter().chain(&cpu.dk).chain(&cpu.dv).chain([
                        &cpu.ddecay,
                        &cpu.dwrite,
                        &cpu.deta,
                    ]))
                {
                    assert!((a - b).abs() < 3e-5, "{a} != {b}");
                }
            }
            #[cfg(not(all(feature = "gpu", not(target_os = "android"))))]
            {
                let _ = cpu;
            }
        }
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn wgsl_parses_and_validates() {
        let m = naga::front::wgsl::parse_str(MATRIX_RECURRENCE_WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("WGSL validate");
    }
}
