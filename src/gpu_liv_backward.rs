//! Optional WebGPU sequence-level LIV backward called from the active recurrent trainer.
//! Tensors are flattened row-major: X[T,E], activations/gradients[T,H],
//! input projection[3,H,E], convolution weights[H,K], output projection[H,H].

#[derive(Clone, Debug, PartialEq)]
pub struct LivBackwardGradients {
    pub input_projection: Vec<f32>,
    pub convolution_weights: Vec<f32>,
    pub output_projection: Vec<f32>,
    pub embeddings: Vec<f32>,
    /// True only when the returned values came from successful GPU dispatch/readback.
    pub used_webgpu_dispatch: bool,
}

#[derive(Clone, Copy)]
struct D {
    t: usize,
    e: usize,
    h: usize,
    k: usize,
}
fn validate(
    d: D,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    z: &[f32],
    q: &[f32],
    v: &[f32],
    p: &[f32],
    w: &[f32],
    o: &[f32],
    dy: &[f32],
) -> Result<(), String> {
    if [d.t, d.e, d.h, d.k]
        .iter()
        .any(|&n| n == 0 || n > u32::MAX as usize)
    {
        return Err("LIV dimensions T, E, H, K must be nonzero u32 values".into());
    }
    let te = d.t.checked_mul(d.e).ok_or("LIV size overflow")?;
    let th = d.t.checked_mul(d.h).ok_or("LIV size overflow")?;
    let he = d.h.checked_mul(d.e).ok_or("LIV size overflow")?;
    let hk = d.h.checked_mul(d.k).ok_or("LIV size overflow")?;
    let hh = d.h.checked_mul(d.h).ok_or("LIV size overflow")?;
    let phe = he.checked_mul(3).ok_or("LIV size overflow")?;
    for (n, s, l) in [
        ("inputs", x, te),
        ("gate_b", b, th),
        ("gate_c", c, th),
        ("content", z, th),
        ("gated_input", q, th),
        ("convolution", v, th),
        ("input_projection", p, phe),
        ("convolution_weights", w, hk),
        ("output_projection", o, hh),
        ("output_gradients", dy, th),
    ] {
        if s.len() != l {
            return Err(format!(
                "LIV {n} length mismatch: expected {l}, got {}",
                s.len()
            ));
        }
        if s.iter().any(|a| !a.is_finite()) {
            return Err(format!("LIV {n} must be finite"));
        }
    }
    Ok(())
}
/// Exact CPU oracle for training.rs `liv_backward_sequence`, preserving its reverse-time accumulation order.
pub fn cpu_liv_backward_sequence(
    t: usize,
    e: usize,
    h: usize,
    k: usize,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    z: &[f32],
    q: &[f32],
    v: &[f32],
    p: &[f32],
    w: &[f32],
    o: &[f32],
    dy: &[f32],
) -> Result<LivBackwardGradients, String> {
    let d = D { t, e, h, k };
    validate(d, x, b, c, z, q, v, p, w, o, dy)?;
    let he = h * e;
    let mut gp = vec![0.; 3 * he];
    let mut gw = vec![0.; h * k];
    let mut go = vec![0.; h * h];
    let mut gx = vec![0.; t * e];
    let mut gq = vec![0.; t * h];
    for ti in (0..t).rev() {
        let mut gc = vec![0.; h];
        for r in 0..h {
            for col in 0..h {
                let ix = r * h + col;
                go[ix] += dy[ti * h + r] * c[ti * h + col] * v[ti * h + col];
                gc[col] += o[ix] * dy[ti * h + r]
            }
        }
        for u in 0..h {
            let gcc = gc[u] * v[ti * h + u];
            let gcv = gc[u] * c[ti * h + u];
            for tap in 0..k {
                let src = ti as isize + tap as isize - (k - 1) as isize;
                if src >= 0 {
                    let si = src as usize;
                    let ix = u * k + tap;
                    gw[ix] += gcv * q[si * h + u];
                    gq[si * h + u] += gcv * w[ix]
                }
            }
            let gg = gq[ti * h + u];
            let gb = gg * z[ti * h + u];
            let gz = gg * b[ti * h + u];
            for j in 0..e {
                let xx = x[ti * e + j];
                let ix = u * e + j;
                gp[ix] += gb * xx;
                gp[he + ix] += gcc * xx;
                gp[2 * he + ix] += gz * xx;
                gx[ti * e + j] += p[ix] * gb + p[he + ix] * gcc + p[2 * he + ix] * gz
            }
        }
    }
    Ok(LivBackwardGradients {
        input_projection: gp,
        convolution_weights: gw,
        output_projection: go,
        embeddings: gx,
        used_webgpu_dispatch: false,
    })
}
/// Prefer WebGPU when requested; any adapter/dispatch/readback failure falls back to the oracle.
pub fn liv_backward_sequence_with_fallback(
    t: usize,
    e: usize,
    h: usize,
    k: usize,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    z: &[f32],
    q: &[f32],
    v: &[f32],
    p: &[f32],
    w: &[f32],
    o: &[f32],
    dy: &[f32],
    prefer_gpu: bool,
) -> Result<LivBackwardGradients, String> {
    let d = D { t, e, h, k };
    validate(d, x, b, c, z, q, v, p, w, o, dy)?;
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    if prefer_gpu {
        if let Ok(mut a) = gpu::run(d, x, b, c, z, q, v, p, w, o, dy) {
            a.used_webgpu_dispatch = true;
            return Ok(a);
        }
    }
    let _ = prefer_gpu;
    cpu_liv_backward_sequence(t, e, h, k, x, b, c, z, q, v, p, w, o, dy)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
const LIV_BACKWARD_WGSL: &str = r#"
struct P{t:u32,e:u32,h:u32,k:u32};@group(0)@binding(0)var<uniform> D:P;@group(0)@binding(1)var<storage,read>I:array<f32>;@group(0)@binding(2)var<storage,read_write>O:array<f32>;
@compute @workgroup_size(1) fn main(){let T=D.t;let E=D.e;let H=D.h;let K=D.k;let HE=H*E;let TH=T*H;let TE=T*E;let HK=H*K;let HH=H*H;let ib=0u;let bb=TE;let cb=bb+TH;let zb=cb+TH;let qb=zb+TH;let vb=qb+TH;let pb=vb+TH;let wb=pb+3u*HE;let ob=wb+HK;let dyb=ob+HH;let gw=3u*HE;let go=gw+HK;let gx=go+HH;let gq=gx+TE;for(var a=0u;a<gq+TH;a++){O[a]=0.0;}var ti=T;loop{if(ti==0u){break;}ti=ti-1u;for(var col=0u;col<H;col++){var gc=0.0;for(var r=0u;r<H;r++){O[go+r*H+col]=O[go+r*H+col]+I[dyb+ti*H+r]*I[cb+ti*H+col]*I[vb+ti*H+col];gc=gc+I[ob+r*H+col]*I[dyb+ti*H+r];}let gcc=gc*I[vb+ti*H+col];let gcv=gc*I[cb+ti*H+col];for(var tap=0u;tap<K;tap++){let src=i32(ti)+i32(tap)-i32(K-1u);if(src>=0){let ix=col*K+tap;O[gw+ix]=O[gw+ix]+gcv*I[qb+u32(src)*H+col];O[gq+u32(src)*H+col]=O[gq+u32(src)*H+col]+gcv*I[wb+ix];}}let gg=O[gq+ti*H+col];let gb=gg*I[zb+ti*H+col];let gz=gg*I[bb+ti*H+col];for(var j=0u;j<E;j++){let xx=I[ib+ti*E+j];let ix=col*E+j;O[ix]=O[ix]+gb*xx;O[HE+ix]=O[HE+ix]+gcc*xx;O[2u*HE+ix]=O[2u*HE+ix]+gz*xx;O[gx+ti*E+j]=O[gx+ti*E+j]+I[pb+ix]*gb+I[pb+HE+ix]*gcc+I[pb+2u*HE+ix]*gz;}}}}
"#;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use wgpu::util::DeviceExt;
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Params {
        t: u32,
        e: u32,
        h: u32,
        k: u32,
    }
    struct R {
        _i: wgpu::Instance,
        d: wgpu::Device,
        q: wgpu::Queue,
        l: wgpu::BindGroupLayout,
        p: wgpu::ComputePipeline,
    }
    static RT: OnceLock<Result<Mutex<R>, String>> = OnceLock::new();
    fn rt() -> Result<&'static Mutex<R>, String> {
        RT.get_or_init(|| {
            let i = wgpu::Instance::default();
            let a = pollster::block_on(i.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
            .ok_or("No LIV GPU adapter")?;
            let (d, q) =
                pollster::block_on(a.request_device(&wgpu::DeviceDescriptor::default(), None))
                    .map_err(|e| e.to_string())?;
            let s = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("liv-backward"),
                source: wgpu::ShaderSource::Wgsl(LIV_BACKWARD_WGSL.into()),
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
                module: &s,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            Ok(Mutex::new(R { _i: i, d, q, l, p }))
        })
        .as_ref()
        .map_err(Clone::clone)
    }
    fn ent(b: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    pub(super) fn run(
        d: D,
        x: &[f32],
        b: &[f32],
        c: &[f32],
        z: &[f32],
        q: &[f32],
        v: &[f32],
        p: &[f32],
        w: &[f32],
        o: &[f32],
        dy: &[f32],
    ) -> Result<LivBackwardGradients, String> {
        let r = rt()?.lock().map_err(|_| "LIV GPU lock poisoned")?;
        let mut input = Vec::new();
        for s in [x, b, c, z, q, v, p, w, o, dy] {
            input.extend_from_slice(s)
        }
        let he = d.h * d.e;
        let te = d.t * d.e;
        let th = d.t * d.h;
        let hk = d.h * d.k;
        let hh = d.h * d.h;
        let n = 3 * he + hk + hh + te + th;
        let sz = (n * 4) as u64;
        let limits = r.d.limits();
        if (input.len() * 4) as u64 > limits.max_storage_buffer_binding_size as u64
            || sz > limits.max_storage_buffer_binding_size as u64
            || sz > limits.max_buffer_size
        {
            return Err("LIV storage exceeds adapter limits".into());
        }
        let ib = r.d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let par = r.d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&Params {
                t: d.t as u32,
                e: d.e as u32,
                h: d.h as u32,
                k: d.k as u32,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let out = r.d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: sz,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = r.d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: sz,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bg = r.d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &r.l,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: par.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ib.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut en =
            r.d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = en.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&r.p);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1)
        }
        en.copy_buffer_to_buffer(&out, 0, &read, 0, sz);
        let (tx, rx) = std::sync::mpsc::channel();
        r.d.push_error_scope(wgpu::ErrorFilter::Validation);
        r.q.submit(Some(en.finish()));
        let _ = r.d.poll(wgpu::Maintain::Wait);
        if let Some(e) = pollster::block_on(r.d.pop_error_scope()) {
            return Err(e.to_string());
        }
        read.slice(..).map_async(wgpu::MapMode::Read, move |x| {
            let _ = tx.send(x);
        });
        let _ = r.d.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let m = read.slice(..).get_mapped_range();
        let a = bytemuck::try_cast_slice::<u8, f32>(&m)
            .map_err(|e| e.to_string())?
            .to_vec();
        drop(m);
        read.unmap();
        let z0 = 3 * he;
        let z1 = z0 + hk;
        let z2 = z1 + hh;
        Ok(LivBackwardGradients {
            input_projection: a[..z0].to_vec(),
            convolution_weights: a[z0..z1].to_vec(),
            output_projection: a[z1..z2].to_vec(),
            embeddings: a[z2..z2 + te].to_vec(),
            used_webgpu_dispatch: true,
        })
    }
}
#[cfg(all(test, feature = "gpu", not(target_os = "android")))]
mod tests {
    use super::*;
    #[test]
    fn wgsl_naga() {
        let m = naga::front::wgsl::parse_str(LIV_BACKWARD_WGSL).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap();
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;
    #[test]
    fn validates_flat_shapes_and_finiteness() {
        assert!(cpu_liv_backward_sequence(
            1,
            1,
            1,
            1,
            &[],
            &[0.],
            &[0.],
            &[0.],
            &[0.],
            &[0.],
            &[0.; 3],
            &[0.],
            &[0.],
            &[0.]
        )
        .is_err());
        let mut x = [0.];
        x[0] = f32::NAN;
        assert!(cpu_liv_backward_sequence(
            1,
            1,
            1,
            1,
            &x,
            &[0.],
            &[0.],
            &[0.],
            &[0.],
            &[0.],
            &[0.; 3],
            &[0.],
            &[0.],
            &[0.]
        )
        .is_err());
    }
}
#[cfg(all(test, feature = "gpu", not(target_os = "android")))]
mod parity {
    use super::*;
    #[test]
    fn gpu_matches_cpu_when_adapter_available() {
        let (t, e, h, k) = (3, 2, 2, 3);
        let x = vec![0.2, -0.1, 0.3, 0.4, -0.5, 0.7];
        let b = vec![0.8, 0.6, 0.5, 0.9, 0.7, 0.4];
        let c = vec![0.3, 0.2, 0.6, 0.7, 0.8, 0.4];
        let z = vec![0.5, -0.2, 0.1, 0.9, -0.4, 0.3];
        let q = vec![0.4, -0.1, 0.2, 0.6, -0.3, 0.8];
        let v = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let p = vec![0.1; 3 * h * e];
        let w = vec![0.2; h * k];
        let o = vec![0.3; h * h];
        let dy = vec![0.4, -0.2, 0.1, 0.5, -0.3, 0.8];
        let cpu =
            cpu_liv_backward_sequence(t, e, h, k, &x, &b, &c, &z, &q, &v, &p, &w, &o, &dy).unwrap();
        let gpu = match gpu::run(D { t, e, h, k }, &x, &b, &c, &z, &q, &v, &p, &w, &o, &dy) {
            Ok(x) => x,
            Err(err) => {
                eprintln!("skipping LIV GPU parity: {err}");
                return;
            }
        };
        for (a, b) in gpu
            .input_projection
            .iter()
            .zip(cpu.input_projection)
            .chain(gpu.convolution_weights.iter().zip(cpu.convolution_weights))
            .chain(gpu.output_projection.iter().zip(cpu.output_projection))
            .chain(gpu.embeddings.iter().zip(cpu.embeddings))
        {
            assert!((a - b).abs() < 2e-5, "{a} != {b}")
        }
    }
}
