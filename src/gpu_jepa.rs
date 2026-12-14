//! GPU implementation of `FutureStateJepa::train_step`.
//!
//! Integration: GPU-enabled non-Android builds export this as
//! `crate::gpu_jepa`. Call `train_step(device, queue, &mut model, states,
//! inputs, targets)`. Pipelines are created per call; callers doing repeated
//! steps should retain/cache `JepaGpu` and call its `train_step` method.
//! Targets are upload-only and never receive gradients.

use crate::jepa::{FutureStateJepa, FutureStateStep};

fn mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("JEPA {what} size overflow"))
}
fn add(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("JEPA {what} offset overflow"))
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    batch: usize,
    comps: usize,
    dim: usize,
    inp: usize,
    hid: usize,
    in_dim: usize,
    params_per: usize,
    out_per: usize,
}
fn validate(
    m: &FutureStateJepa,
    s: &[Vec<Vec<f32>>],
    x: &[Vec<f32>],
    t: &[Vec<Vec<f32>>],
) -> Result<Shape, String> {
    let c = &m.config;
    let b = s.len();
    let nc = m.heads.len();
    if b == 0 || nc == 0 || c.state_dim == 0 || c.input_dim == 0 || c.hidden == 0 {
        return Err("JEPA batch, component and configured dimensions must be nonzero".into());
    }
    if x.len() != b || t.len() != b {
        return Err("JEPA batch length mismatch".into());
    }
    if !c.lr.is_finite() || c.lr < 0.0 || !c.sigreg_weight.is_finite() || c.sigreg_weight < 0.0 {
        return Err("JEPA learning rate and SIGReg weight must be finite and nonnegative".into());
    }
    if c.horizon == 0 || !c.ema_decay.is_finite() || !(0.0..1.0).contains(&c.ema_decay) {
        return Err("JEPA horizon must be nonzero and EMA decay must be in [0,1)".into());
    }
    let d = c.state_dim;
    let ni = c.input_dim;
    let h = c.hidden;
    let id = add(d, ni, "input dimension")?;
    let p = add(
        add(mul(h, id, "w1")?, h, "b1")?,
        add(mul(d, h, "w2")?, d, "b2")?,
        "head params",
    )?;
    if h > 256 || d > 256 {
        return Err("JEPA GPU kernel supports hidden and state dimensions up to 256".into());
    }
    let o = add(
        p,
        add(
            add(
                mul(b, d, "state gradients")?,
                mul(b, ni, "input gradients")?,
                "gradient outputs",
            )?,
            1,
            "energy readout",
        )?,
        "output stride",
    )?;
    for (ci, head) in m.heads.iter().enumerate() {
        if (head.state_dim, head.input_dim, head.hid, head.residual) != (d, ni, h, c.residual) {
            return Err(format!("JEPA head {ci} config mismatch"));
        }
        for (name, v, n) in [
            ("w1", &head.w1, mul(h, id, "w1")?),
            ("b1", &head.b1, h),
            ("w2", &head.w2, mul(d, h, "w2")?),
            ("b2", &head.b2, d),
        ] {
            if v.len() != n || v.iter().any(|z| !z.is_finite()) {
                return Err(format!(
                    "JEPA head {ci} {name} has invalid length or non-finite values"
                ));
            }
        }
    }
    for bi in 0..b {
        if s[bi].len() != nc || t[bi].len() != nc || x[bi].len() != ni {
            return Err(format!("JEPA malformed batch row {bi}"));
        }
        if x[bi].iter().any(|v| !v.is_finite()) {
            return Err("JEPA inputs must be finite".into());
        }
        for ci in 0..nc {
            if s[bi][ci].len() != d
                || t[bi][ci].len() != d
                || s[bi][ci].iter().chain(&t[bi][ci]).any(|v| !v.is_finite())
            {
                return Err(format!(
                    "JEPA malformed/non-finite state or target at [{bi}][{ci}]"
                ));
            }
        }
    }
    let total = mul(nc, o, "packed output")?;
    let packed_params = mul(nc, p, "packed parameters")?;
    let data_per_row = add(
        add(mul(nc, d, "states")?, ni, "inputs")?,
        mul(nc, d, "targets")?,
        "data row",
    )?;
    let packed_data = mul(b, data_per_row, "packed batch")?;
    for n in [b, nc, d, ni, h, id, p, o, total, packed_params, packed_data] {
        if n > u32::MAX as usize {
            return Err("JEPA shader index/offset exceeds u32".into());
        }
    }
    Ok(Shape {
        batch: b,
        comps: nc,
        dim: d,
        inp: ni,
        hid: h,
        in_dim: id,
        params_per: p,
        out_per: o,
    })
}

/// Reusable WebGPU pipelines. Device and queue are supplied by the host; this
/// module does not request an adapter or own device lifetime.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub struct JepaGpu {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}
#[cfg(all(feature = "gpu", not(target_os = "android")))]
impl JepaGpu {
    pub fn new(device: &wgpu::Device) -> Result<Self, String> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("future-state-jepa"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("future-state-jepa-layout"),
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
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jepa-pl"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("jepa-train"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("train"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { pipeline, layout })
    }
    pub fn train_step(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        m: &mut FutureStateJepa,
        states: &[Vec<Vec<f32>>],
        inputs: &[Vec<f32>],
        targets: &[Vec<Vec<f32>>],
    ) -> Result<FutureStateStep, String> {
        use wgpu::util::DeviceExt;
        let sh = validate(m, states, inputs, targets)?;
        if sh.comps as u32 > device.limits().max_compute_workgroups_per_dimension {
            return Err("JEPA component count exceeds device workgroup dispatch limit".into());
        }
        let mut params = Vec::with_capacity(sh.comps * sh.params_per);
        for hd in &m.heads {
            params.extend_from_slice(&hd.w1);
            params.extend_from_slice(&hd.b1);
            params.extend_from_slice(&hd.w2);
            params.extend_from_slice(&hd.b2);
        }
        let mut data = Vec::new();
        for b in 0..sh.batch {
            for c in 0..sh.comps {
                data.extend_from_slice(&states[b][c]);
            }
            data.extend_from_slice(&inputs[b]);
            for c in 0..sh.comps {
                data.extend_from_slice(&targets[b][c]);
            }
        }
        let out_len = mul(sh.comps, sh.out_per, "output")?;
        let pbytes = mul(params.len(), 4, "parameter bytes")?;
        let dbytes = mul(data.len(), 4, "input bytes")?;
        let obytes = mul(out_len, 4, "output bytes")?;
        for (label, n) in [
            ("parameters", pbytes),
            ("batch", dbytes),
            ("output", obytes),
        ] {
            if n as u64 > device.limits().max_storage_buffer_binding_size as u64
                || n as u64 > device.limits().max_buffer_size
            {
                return Err(format!("JEPA {label} buffer exceeds device limits"));
            }
        }
        let uni = [
            sh.batch as u32,
            sh.comps as u32,
            sh.dim as u32,
            sh.inp as u32,
            sh.hid as u32,
            sh.in_dim as u32,
            sh.params_per as u32,
            sh.out_per as u32,
            u32::from(m.config.residual),
        ];
        let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jepa-uniform"),
            contents: bytemuck::cast_slice(&uni),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jepa-heads"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let db = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jepa-examples"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ob = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jepa-gradients"),
            size: obytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jepa-bind"),
            layout: &self.layout,
            entries: &[
                binding(0, &ub),
                binding(1, &pb),
                binding(2, &db),
                binding(3, &ob),
            ],
        });
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jepa-readback"),
            size: obytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (tx, rx) = std::sync::mpsc::channel();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("jepa-encode"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("jepa-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(sh.comps as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&ob, 0, &rb, 0, obytes as u64);
        queue.submit(Some(enc.finish()));
        rb.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("JEPA GPU readback callback failed: {e}"))?
            .map_err(|e| format!("JEPA GPU readback failed: {e}"))?;
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            rb.unmap();
            return Err(format!("JEPA GPU validation error: {e}"));
        }
        let mapped = rb.slice(..).get_mapped_range();
        let values: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        rb.unmap();
        if values.iter().any(|v| !v.is_finite()) {
            return Err("JEPA GPU produced non-finite values".into());
        }
        let lr = m.config.lr;
        for c in 0..sh.comps {
            let base = c * sh.out_per;
            let head = &m.heads[c];
            let params = head
                .w1
                .iter()
                .chain(&head.b1)
                .chain(&head.w2)
                .chain(&head.b2);
            if params
                .zip(&values[base..base + sh.params_per])
                .any(|(old, grad)| !(old - lr * grad).is_finite())
            {
                return Err("JEPA SGD update would produce non-finite parameters".into());
            }
        }
        let (mut gs, mut gi) = (
            vec![vec![vec![0.0; sh.dim]; sh.comps]; sh.batch],
            vec![vec![0.0; sh.inp]; sh.batch],
        );
        let mut pe = vec![0.0f64; sh.comps];
        for c in 0..sh.comps {
            let base = c * sh.out_per;
            let p = sh.params_per;
            for i in 0..p {
                let head = &mut m.heads[c];
                let slot = if i < sh.hid * sh.in_dim {
                    &mut head.w1[i]
                } else if i < sh.hid * sh.in_dim + sh.hid {
                    &mut head.b1[i - sh.hid * sh.in_dim]
                } else if i < sh.hid * sh.in_dim + sh.hid + sh.dim * sh.hid {
                    &mut head.w2[i - sh.hid * sh.in_dim - sh.hid]
                } else {
                    &mut head.b2[i - sh.hid * sh.in_dim - sh.hid - sh.dim * sh.hid]
                };
                *slot -= lr * values[base + i];
            }
            let mut off = base + p;
            for b in 0..sh.batch {
                gs[b][c].copy_from_slice(&values[off..off + sh.dim]);
                off += sh.dim;
            }
            for b in 0..sh.batch {
                for j in 0..sh.inp {
                    gi[b][j] += values[off + j];
                }
                off += sh.inp;
            }
            pe[c] = values[base + sh.out_per - 1] as f64;
        }
        let sig = m.sigreg_penalty_states(states);
        if m.config.sigreg_weight > 0.0 && sh.batch >= 2 {
            let w = m.config.sigreg_weight / (sh.comps * sh.dim) as f32;
            for c in 0..sh.comps {
                for j in 0..sh.dim {
                    let mean = states.iter().map(|s| s[c][j]).sum::<f32>() / sh.batch as f32;
                    let var = states
                        .iter()
                        .map(|s| {
                            let d = s[c][j] - mean;
                            d * d
                        })
                        .sum::<f32>()
                        / sh.batch as f32;
                    let std = var.sqrt().max(1e-6);
                    for b in 0..sh.batch {
                        gs[b][c][j] += w
                            * (2.0 * mean / sh.batch as f32
                                + 2.0 * (std - 1.0) * (states[b][c][j] - mean)
                                    / (sh.batch as f32 * std));
                    }
                }
            }
        }
        Ok(FutureStateStep {
            energy: pe.iter().sum(),
            per_component_energy: pe,
            sigreg: sig,
            grad_states: gs,
            grad_inputs: gi,
        })
    }
}
#[cfg(all(feature = "gpu", not(target_os = "android")))]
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
#[cfg(all(feature = "gpu", not(target_os = "android")))]
fn binding<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Convenience API using a temporary pipeline. For repeated calls retain `JepaGpu`.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn train_step(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    m: &mut FutureStateJepa,
    s: &[Vec<Vec<f32>>],
    x: &[Vec<f32>],
    t: &[Vec<Vec<f32>>],
) -> Result<FutureStateStep, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let p = JepaGpu::new(device)?;
        p.train_step(device, queue, m, s, x, t)
    }))
    .map_err(|_| "recoverable JEPA GPU operation failed (wgpu panic)".to_string())?
}
#[cfg(any(not(feature = "gpu"), target_os = "android"))]
pub fn train_step(
    _: &(),
    _: &(),
    _: &mut FutureStateJepa,
    _: &[Vec<Vec<f32>>],
    _: &[Vec<f32>],
    _: &[Vec<Vec<f32>>],
) -> Result<FutureStateStep, String> {
    Err("GPU JEPA is unavailable in this CPU-only build; enable feature `gpu` on a non-Android target".into())
}

const WGSL: &str = r#"
struct P { batch:u32, comps:u32, dim:u32, inp:u32, hid:u32, in_dim:u32, psize:u32, osize:u32, residual:u32, }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> heads:array<f32>;
@group(0) @binding(2) var<storage,read> data:array<f32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
fn dbase(b:u32)->u32{return b*(p.comps*p.dim+p.inp+p.comps*p.dim);}
@compute @workgroup_size(1) fn train(@builtin(global_invocation_id) gid:vec3<u32>){
 let c=gid.x;if(c>=p.comps){return;} let hp=c*p.psize;let gw1=hp;let gb1=gw1+p.hid*p.in_dim;let gw2=gb1+p.hid;let gb2=gw2+p.dim*p.hid;let ob=c*p.osize;
 for(var i=0u;i<p.osize;i++){out[ob+i]=0.0;}
 let gs=ob+p.psize;let gi=gs+p.batch*p.dim;
 for(var b=0u;b<p.batch;b++){let base=dbase(b);let so=base+c*p.dim;let io=base+p.comps*p.dim;let to=io+p.inp+c*p.dim;
 var hs:array<f32,256>; if(p.hid>256u){return;}
 for(var j=0u;j<p.hid;j++){var a=heads[gb1+j];for(var k=0u;k<p.in_dim;k++){var v:f32;if(k<p.dim){v=data[so+k];}else{v=data[io+k-p.dim];}a+=heads[gw1+j*p.in_dim+k]*v;}hs[j]=tanh(a);}
 var delta:array<f32,256>;for(var i=0u;i<p.dim;i++){var y=heads[gb2+i];if(p.residual!=0u){y+=data[so+i];}for(var j=0u;j<p.hid;j++){y+=heads[gw2+i*p.hid+j]*hs[j];}let diff=y-data[to+i];let dout=2.0*diff/(f32(p.dim*p.batch));delta[i]=dout;out[ob+p.osize-1]+=diff*diff/(f32(p.dim*p.batch));out[ob+gb2-gw1+i]+=dout;for(var j=0u;j<p.hid;j++){out[ob+gw2-gw1+i*p.hid+j]+=dout*hs[j];}out[gs+b*p.dim+i]+=select(0.0,dout,p.residual!=0u);}
 for(var j=0u;j<p.hid;j++){var dh=0.0;for(var i=0u;i<p.dim;i++){dh+=heads[gw2+i*p.hid+j]*delta[i];}dh*=1.0-hs[j]*hs[j];out[ob+gb1-gw1+j]+=dh;for(var k=0u;k<p.in_dim;k++){var v:f32;if(k<p.dim){v=data[so+k];}else{v=data[io+k-p.dim];}out[ob+j*p.in_dim+k]+=dh*v;if(k<p.dim){out[gs+b*p.dim+k]+=heads[gw1+j*p.in_dim+k]*dh;}else{out[gi+b*p.inp+k-p.dim]+=heads[gw1+j*p.in_dim+k]*dh;}}}
 }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn naga_accepts_shader() {
        let m = naga::front::wgsl::parse_str(WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("WGSL validate");
    }
    #[test]
    fn validates_dimensions_and_finiteness() {
        let m = FutureStateJepa::new(
            2,
            crate::jepa::FutureStateConfig {
                state_dim: 2,
                input_dim: 1,
                hidden: 3,
                horizon: 1,
                ..Default::default()
            },
            7,
        );
        let s = vec![vec![vec![0.; 2]; 2]; 2];
        let x = vec![vec![0.; 1]; 2];
        let t = s.clone();
        assert!(validate(&m, &s, &x, &t).is_ok());
        assert!(validate(&m, &s[..1], &x, &t).is_err());
        let mut bad = s.clone();
        bad[0][0][0] = f32::NAN;
        assert!(validate(&m, &bad, &x, &t).is_err());
    }
    #[test]
    fn checks_output_packing_overflow() {
        assert!(mul(usize::MAX, 2, "test").is_err());
        assert!(add(usize::MAX, 1, "test").is_err());
    }
}
