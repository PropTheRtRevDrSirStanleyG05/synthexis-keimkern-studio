//! GPU forward path for KeimKern's combined ROSA + SuLoRA component.
//!
//! Seeded ternary bases are generated in WGSL with the same 32-bit-emulated
//! 64-bit hash as the procedural projection kernel. Only learned codes/scales,
//! router logits and the current input are uploaded per call. The active model
//! dispatches this in inference and retains the exact CPU path as fallback.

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
    pub x_in: &'a [f32],
    pub inp: &'a [f32],
    /// Up to eight historical 16-bit sign masks, oldest first; current mask is appended.
    pub rosa_history: &'a [u16],
    pub rosa_codes: &'a [f32],
    pub expert_scales: &'a [f32],
    pub router_logits: &'a [f32],
}

fn product(a: usize, b: usize, name: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("ROSA/SuLoRA {name} size overflow"))
}
fn shader_u32(v: usize, name: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("ROSA/SuLoRA {name} does not fit shader u32"))
}
fn patterns(input: &Inputs<'_>) -> Result<[usize; ROSA_CHANNELS], String> {
    if input.hidden == 0 || input.hidden > u32::MAX as usize {
        return Err("ROSA/SuLoRA hidden width must be positive and fit shader indexing".into());
    }
    if input.rosa_history.len() > 8 {
        return Err("ROSA history exceeds KeimKern's eight-mask limit".into());
    }
    for (name, actual, expected) in [
        ("x_in", input.x_in.len(), input.hidden),
        ("inp", input.inp.len(), input.hidden),
        (
            "ROSA codes",
            input.rosa_codes.len(),
            ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM,
        ),
        (
            "expert scales",
            input.expert_scales.len(),
            SULORA_EXPERTS * SULORA_DIM,
        ),
        ("router logits", input.router_logits.len(), SULORA_EXPERTS),
    ] {
        if actual != expected {
            return Err(format!(
                "ROSA/SuLoRA {name} length mismatch: expected {expected}, got {actual}"
            ));
        }
    }
    if input
        .x_in
        .iter()
        .chain(input.inp)
        .chain(input.rosa_codes)
        .chain(input.expert_scales)
        .chain(input.router_logits)
        .any(|v| !v.is_finite())
    {
        return Err("ROSA/SuLoRA inputs must be finite".into());
    }
    let mut masks = input.rosa_history.to_vec();
    let mut current = 0u16;
    for ch in 0..ROSA_CHANNELS.min(input.hidden) {
        if input.x_in[ch] >= 0.0 {
            current |= 1 << ch;
        }
    }
    masks.push(current);
    let mut result = [0usize; ROSA_CHANNELS];
    for (ch, result_ch) in result.iter_mut().enumerate() {
        let mut pat = 0;
        for suffix in 0..4 {
            let index = masks.len() as isize - 4 + suffix;
            if index >= 0 && masks[index as usize] & (1 << ch) != 0 {
                pat |= 1 << suffix;
            }
        }
        *result_ch = pat;
    }
    Ok(result)
}

/// Exact CPU reference for the active `KeimModel::comp_forward` residual.
pub fn cpu_forward(input: &Inputs<'_>) -> Result<Vec<f32>, String> {
    let selected_patterns = patterns(input)?;
    let h = input.hidden;
    let rosa_seed = input.seed ^ 0x205a;
    let sulora_seed = input.seed ^ 0x501a;
    let mut out = vec![0.0f32; h];
    for ch in 0..ROSA_CHANNELS {
        let pat = selected_patterns[ch];
        for code in 0..ROSA_CODE_DIM {
            let idx = (ch * ROSA_PATTERNS + pat) * ROSA_CODE_DIM + code;
            for c in 0..h {
                out[c] += input.rosa_codes[idx] * 0.1 * basis_trit(rosa_seed, idx, 0, c);
            }
        }
    }
    let maximum = input
        .router_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut route = input
        .router_logits
        .iter()
        .map(|v| (v - maximum).exp())
        .collect::<Vec<_>>();
    let sum = route.iter().sum::<f32>();
    for weight in &mut route {
        *weight /= sum;
    }
    let norm = (SULORA_DIM as f32).sqrt();
    for m in 0..SULORA_DIM {
        let mut projection = 0.0;
        for j in 0..h {
            projection += basis_trit(sulora_seed, m, 0, j) * input.inp[j];
        }
        projection /= (h as f32).sqrt();
        let scale = (0..SULORA_EXPERTS)
            .map(|ex| route[ex] * input.expert_scales[ex * SULORA_DIM + m])
            .sum::<f32>();
        let y = projection * scale;
        for c in 0..h {
            out[c] += basis_trit(sulora_seed, m, 0, c) * y / norm;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct PackedInput {
    pub hidden: u32,
    pub inp_offset: u32,
    pub codes_offset: u32,
    pub scales_offset: u32,
    pub logits_offset: u32,
    pub patterns_offset: u32,
    pub rosa_seed: u64,
    pub sulora_seed: u64,
    pub data: Vec<f32>,
}

/// Concatenate the small dynamic inputs. Seeded basis tensors stay procedural.
pub fn pack_inputs(input: &Inputs<'_>) -> Result<PackedInput, String> {
    let pats = patterns(input)?;
    let mut data = Vec::new();
    let mut offsets = [0u32; 5];
    for (i, slice) in [
        input.inp,
        input.rosa_codes,
        input.expert_scales,
        input.router_logits,
    ]
    .iter()
    .enumerate()
    {
        offsets[i] = shader_u32(data.len(), "packed offset")?;
        data.len()
            .checked_add(slice.len())
            .ok_or_else(|| "ROSA/SuLoRA packed size overflow".to_string())?;
        data.extend_from_slice(slice);
    }
    offsets[4] = shader_u32(data.len(), "pattern offset")?;
    data.extend(pats.iter().map(|&p| p as f32));
    shader_u32(data.len(), "packed element count")?;
    product(data.len(), std::mem::size_of::<f32>(), "packed byte")?;
    Ok(PackedInput {
        hidden: shader_u32(input.hidden, "hidden width")?,
        inp_offset: offsets[0],
        codes_offset: offsets[1],
        scales_offset: offsets[2],
        logits_offset: offsets[3],
        patterns_offset: offsets[4],
        rosa_seed: input.seed ^ 0x205a,
        sulora_seed: input.seed ^ 0x501a,
        data,
    })
}

pub const WGSL: &str = r#"
struct P { hidden:u32, inp:u32, codes:u32, scales:u32, logits:u32, patterns:u32, rosa_lo:u32, rosa_hi:u32, sulora_lo:u32, sulora_hi:u32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read> packed:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(3) var<storage,read_write> scratch:array<f32>;
fn mul32(a:u32,b:u32)->vec2<u32>{
 let a0=a&0xffffu;let a1=a>>16u;let b0=b&0xffffu;let b1=b>>16u;
 let p0=a0*b0;let p1=a0*b1;let p2=a1*b0;let p3=a1*b1;
 let mid=(p0>>16u)+(p1&0xffffu)+(p2&0xffffu);
 return vec2<u32>((p0&0xffffu)|(mid<<16u),p3+(p1>>16u)+(p2>>16u)+(mid>>16u));
}
fn mul64(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 let lo=mul32(a.x,b.x);let cross0=mul32(a.x,b.y).x;let cross1=mul32(a.y,b.x).x;
 return vec2<u32>(lo.x,lo.y+cross0+cross1);
}
fn basis_block(k:u32,block:u32,seed:vec2<u32>)->vec2<u32>{
 var x=seed^mul64(vec2<u32>(k,0u),vec2<u32>(0x6659fd93u,0xd6e8feb8u))
 ^mul64(vec2<u32>(0u,0u),vec2<u32>(0x78bd642fu,0xa0761d64u))
 ^mul64(vec2<u32>(block,0u),vec2<u32>(0xa0b428dbu,0xe7037ed1u));
 x=mul64(x,vec2<u32>(0x7f4a7c15u,0x9e3779b9u));
 x=x^vec2<u32>((x.x>>29u)|(x.y<<3u),x.y>>29u);
 x=mul64(x,vec2<u32>(0x1ce4e5b9u,0xbf58476du));
 return x^vec2<u32>(x.y,0u);
}
fn basis_trit(k:u32,col:u32,seed:vec2<u32>)->f32{
 let packed_bits=basis_block(k,col/32u,seed);let j=col%32u;var bits:u32;
 if(j<16u){bits=(packed_bits.x>>(j*2u))&3u;}else{bits=(packed_bits.y>>((j-16u)*2u))&3u;}
 if(bits==0u){return -1.0;}if(bits==2u){return 1.0;}return 0.0;
}
@compute @workgroup_size(64)
fn project_sulora(@builtin(global_invocation_id) gid:vec3<u32>){
 let m=gid.x;if(m>=32u){return;}
 var maximum=packed[p.logits];for(var ex=1u;ex<8u;ex++){maximum=max(maximum,packed[p.logits+ex]);}
 var denominator=0.0;for(var ex=0u;ex<8u;ex++){denominator+=exp(packed[p.logits+ex]-maximum);}
 var projection=0.0;let seed=vec2<u32>(p.sulora_lo,p.sulora_hi);
 for(var j=0u;j<p.hidden;j++){projection+=basis_trit(m,j,seed)*packed[p.inp+j];}
 projection*=inverseSqrt(f32(p.hidden));
 var scale=0.0;for(var ex=0u;ex<8u;ex++){
  scale+=(exp(packed[p.logits+ex]-maximum)/denominator)*packed[p.scales+ex*32u+m];
 }
 scratch[m]=projection*scale*inverseSqrt(32.0);
}
@compute @workgroup_size(64)
fn rosa_sulora(@builtin(global_invocation_id) gid:vec3<u32>){
 let c=gid.x;if(c>=p.hidden){return;}var value=0.0;
 let rosa_seed=vec2<u32>(p.rosa_lo,p.rosa_hi);let sulora_seed=vec2<u32>(p.sulora_lo,p.sulora_hi);
 for(var ch=0u;ch<16u;ch++){
  let pat=u32(packed[p.patterns+ch]);
  for(var code=0u;code<8u;code++){
   let idx=(ch*16u+pat)*8u+code;
   value+=packed[p.codes+idx]*0.1*basis_trit(idx,c,rosa_seed);
  }
 }
 for(var m=0u;m<32u;m++){value+=basis_trit(m,c,sulora_seed)*scratch[m];}
 output[c]=value;
}
"#;

#[cfg(all(feature = "gpu", not(target_os = "android")))]
struct GpuRosaEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    project: wgpu::ComputePipeline,
    forward: wgpu::ComputePipeline,
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
impl GpuRosaEngine {
    fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or("no GPU adapter found for ROSA/SuLoRA; use CPU fallback")?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("keimkern-rosa-sulora"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("ROSA/SuLoRA request_device failed: {e}"))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("keimkern-rosa-sulora"),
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
            label: Some("keimkern-rosa-sulora-layout"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("keimkern-rosa-sulora-pipeline-layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry_point, label| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let project = pipeline("project_sulora", "keimkern-sulora-project");
        let forward = pipeline("rosa_sulora", "keimkern-rosa-sulora-forward");
        Ok(Self {
            device,
            queue,
            layout,
            project,
            forward,
        })
    }

    fn forward(&self, packed: &PackedInput) -> Result<Vec<f32>, String> {
        use wgpu::util::DeviceExt;
        let limits = self.device.limits();
        if limits.max_storage_buffers_per_shader_stage < 3 {
            return Err("ROSA/SuLoRA requires three storage bindings".into());
        }
        let input_bytes = product(packed.data.len(), 4, "input byte")? as u64;
        let output_bytes = product(packed.hidden as usize, 4, "output byte")? as u64;
        let scratch_bytes = (SULORA_DIM * 4) as u64;
        for (label, bytes) in [
            ("packed input", input_bytes),
            ("output", output_bytes),
            ("scratch", scratch_bytes),
        ] {
            if bytes > limits.max_buffer_size
                || bytes > limits.max_storage_buffer_binding_size as u64
            {
                return Err(format!("ROSA/SuLoRA {label} exceeds device limits"));
            }
        }
        if packed.hidden == 0 || packed.data.is_empty() {
            return Err("ROSA/SuLoRA packed input/hidden width must be nonempty".into());
        }
        let output_groups = (packed.hidden as usize).div_ceil(64);
        if output_groups as u32 > limits.max_compute_workgroups_per_dimension {
            return Err("ROSA/SuLoRA dispatch exceeds device workgroup limit".into());
        }
        let params = [
            packed.hidden,
            packed.inp_offset,
            packed.codes_offset,
            packed.scales_offset,
            packed.logits_offset,
            packed.patterns_offset,
            packed.rosa_seed as u32,
            (packed.rosa_seed >> 32) as u32,
            packed.sulora_seed as u32,
            (packed.sulora_seed >> 32) as u32,
        ];
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rosa-sulora-params"),
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rosa-sulora-input"),
                contents: bytemuck::cast_slice(&packed.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rosa-sulora-output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sulora-projection-scratch"),
            size: scratch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rosa-sulora-readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rosa-sulora-bind-group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.as_entire_binding(),
                },
            ],
        });
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rosa-sulora-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sulora-projection-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.project);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rosa-sulora-output-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.forward);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(output_groups as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::Maintain::Wait);
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(format!("ROSA/SuLoRA GPU validation failed: {error}"));
        }
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("ROSA/SuLoRA readback callback failed: {e}"))?
            .map_err(|e| format!("ROSA/SuLoRA readback failed: {e}"))?;
        let mapped = slice.get_mapped_range();
        let output: Vec<f32> = bytemuck::try_cast_slice::<u8, f32>(&mapped)
            .map_err(|e| format!("ROSA/SuLoRA readback data invalid: {e}"))?
            .to_vec();
        drop(mapped);
        readback.unmap();
        if output.iter().any(|v| !v.is_finite()) {
            return Err("ROSA/SuLoRA GPU produced non-finite values".into());
        }
        Ok(output)
    }
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
static ENGINE: OnceLock<Result<Mutex<GpuRosaEngine>, String>> = OnceLock::new();

/// Try cached GPU execution; callers should keep their CPU reference fallback.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub fn try_forward(input: &Inputs<'_>) -> Result<Vec<f32>, String> {
    let packed = pack_inputs(input)?;
    let cached = ENGINE.get_or_init(|| GpuRosaEngine::new().map(Mutex::new));
    let mutex = cached.as_ref().map_err(Clone::clone)?;
    let guard = mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let engine = &*guard;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.forward(&packed)))
        .map_err(|_| "ROSA/SuLoRA GPU operation failed (wgpu panic)".to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = 65;
        let x = (0..h).map(|i| i as f32 - 2.0).collect();
        let inp = (0..h).map(|i| (i as f32 + 1.0) * 0.2).collect();
        let codes = (0..ROSA_CHANNELS * ROSA_PATTERNS * ROSA_CODE_DIM)
            .map(|i| (i % 11) as f32 * 0.01)
            .collect();
        let scales = (0..SULORA_EXPERTS * SULORA_DIM)
            .map(|i| (i % 7) as f32 * 0.03)
            .collect();
        let logits = (0..SULORA_EXPERTS).map(|i| i as f32 * 0.1 - 0.3).collect();
        (x, inp, codes, scales, logits)
    }
    fn input<'a>(v: &'a (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)) -> Inputs<'a> {
        Inputs {
            hidden: v.0.len(),
            seed: 17,
            x_in: &v.0,
            inp: &v.1,
            rosa_history: &[0b10101, 0b00111, 0b01100],
            rosa_codes: &v.2,
            expert_scales: &v.3,
            router_logits: &v.4,
        }
    }

    #[test]
    fn cpu_reference_and_suffix_patterns() {
        let v = sample();
        let i = input(&v);
        let output = cpu_forward(&i).unwrap();
        assert_eq!(output.len(), 65);
        assert!(output.iter().all(|v| v.is_finite()));
        assert_eq!(patterns(&i).unwrap()[0], 0b0011);
    }

    #[test]
    fn rejects_malformed_or_nonfinite_tensors() {
        let v = sample();
        let i = input(&v);
        let bad = Inputs {
            rosa_codes: &v.2[..v.2.len() - 1],
            ..i
        };
        assert!(cpu_forward(&bad).is_err());
        let mut nan = v.0.clone();
        nan[0] = f32::NAN;
        assert!(cpu_forward(&Inputs { x_in: &nan, ..i }).is_err());
    }

    #[test]
    fn packed_offsets_and_contents_match_contract() {
        let v = sample();
        let i = input(&v);
        let p = pack_inputs(&i).unwrap();
        assert_eq!(
            [
                p.inp_offset,
                p.codes_offset,
                p.scales_offset,
                p.logits_offset,
                p.patterns_offset
            ],
            [0, 65, 65 + 2048, 65 + 2048 + 256, 65 + 2048 + 256 + 8]
        );
        assert_eq!(&p.data[0..65], v.1.as_slice());
        assert_eq!(
            &p.data[p.patterns_offset as usize..],
            patterns(&i)
                .unwrap()
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
        );
        assert_eq!(p.rosa_seed, 17 ^ 0x205a);
        assert_eq!(p.sulora_seed, 17 ^ 0x501a);
    }

    #[test]
    fn wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL validation");
    }

    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn gpu_forward_matches_cpu_when_adapter_is_available() {
        let v = sample();
        let i = input(&v);
        let packed = pack_inputs(&i).unwrap();
        let engine = match GpuRosaEngine::new() {
            Ok(engine) => engine,
            Err(reason) => {
                eprintln!("skipping ROSA/SuLoRA adapter parity: {reason}");
                return;
            }
        };
        let actual = engine.forward(&packed).expect("GPU forward");
        let expected = cpu_forward(&i).unwrap();
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 3.0e-4, "{actual} != {expected}");
        }
    }
}
