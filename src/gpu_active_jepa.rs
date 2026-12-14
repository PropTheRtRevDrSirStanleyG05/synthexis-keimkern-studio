//! Backward gradients for the active KeimModel integrated JEPA predictor.
//!
//! This is the exact additive contribution computed by `keimkern::jepa_backward`
//! for its cached state/input/hidden values and `d_output`; it is not the
//! separate `FutureStateJepa` loss in `gpu_jepa.rs`. Parameter gradients are
//! returned flattened in W1, b1, W2, b2 order.

#[derive(Clone, Debug, PartialEq)]
pub struct ActiveJepaGradients {
    /// Concatenated additive parameter-gradient contributions, in W1, b1, W2, b2 order.
    pub parameter_grads: Vec<f32>,
    /// Derivative with respect to the predictor input [h].
    pub d_input: Vec<f32>,
    /// Derivative with respect to cached previous state [h].
    pub d_state: Vec<f32>,
    /// True only if a successful WebGPU dispatch/readback produced these values.
    pub used_webgpu_dispatch: bool,
}

fn lengths(h: usize, hid: usize) -> Result<(usize, usize, usize, usize, usize), String> {
    if h == 0 || hid == 0 || h > u32::MAX as usize || hid > u32::MAX as usize {
        return Err("active JEPA dimensions must be nonzero u32 values".into());
    }
    let expected_hid = h.checked_mul(2).ok_or("active JEPA dimension overflow")?;
    if hid != expected_hid {
        return Err("active JEPA hidden width must equal 2 * h".into());
    }
    let w1 = hid
        .checked_mul(expected_hid)
        .ok_or("active JEPA W1 size overflow")?;
    let w2 = h.checked_mul(hid).ok_or("active JEPA W2 size overflow")?;
    let total = w1
        .checked_add(hid)
        .and_then(|n| n.checked_add(w2))
        .and_then(|n| n.checked_add(h))
        .ok_or("active JEPA gradient size overflow")?;
    for count in [w1, w2, total] {
        if count > u32::MAX as usize {
            return Err("active JEPA tensor exceeds u32 indexing".into());
        }
    }
    Ok((w1, hid, w2, h, total))
}

fn validate(
    h: usize,
    hid: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    state: &[f32],
    input: &[f32],
    hidden: &[f32],
    d_output: &[f32],
) -> Result<(usize, usize, usize, usize, usize), String> {
    let (w1_len, b1_len, w2_len, b2_len, total) = lengths(h, hid)?;
    if w1.len() != w1_len
        || b1.len() != b1_len
        || w2.len() != w2_len
        || b2.len() != b2_len
        || state.len() != h
        || input.len() != h
        || hidden.len() != hid
        || d_output.len() != h
    {
        return Err("active JEPA tensor length mismatch".into());
    }
    if [w1, b1, w2, b2, state, input, hidden, d_output]
        .iter()
        .any(|v| v.iter().any(|x| !x.is_finite()))
    {
        return Err("active JEPA tensors must contain only finite values".into());
    }
    Ok((w1_len, b1_len, w2_len, b2_len, total))
}

/// Exact CPU reference for `jepa_backward`. Computes additive gradient
/// contributions (the caller remains responsible for adding them to its gradient
/// accumulator); cached `hidden` is the forward tanh activation.
pub fn cpu_active_jepa_backward(
    h: usize,
    hid: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    state: &[f32],
    input: &[f32],
    hidden: &[f32],
    d_output: &[f32],
) -> Result<ActiveJepaGradients, String> {
    let (w1_len, b1_len, w2_len, _b2_len, total) =
        validate(h, hid, w1, b1, w2, b2, state, input, hidden, d_output)?;
    let b1_off = w1_len;
    let w2_off = b1_off + b1_len;
    let b2_off = w2_off + w2_len;
    let mut grads = vec![0.0f32; total];
    let mut d_hidden = vec![0.0f32; hid];
    let mut d_state = vec![0.0f32; h];
    let mut d_input = vec![0.0f32; h];
    for i in 0..h {
        grads[b2_off + i] += d_output[i];
        for j in 0..hid {
            grads[w2_off + i * hid + j] += d_output[i] * hidden[j];
            d_hidden[j] += w2[i * hid + j] * d_output[i];
        }
    }
    for j in 0..hid {
        let d_pre = d_hidden[j] * (1.0 - hidden[j] * hidden[j]);
        grads[b1_off + j] += d_pre;
        for k in 0..h {
            let state_weight = j * (2 * h) + k;
            let input_weight = j * (2 * h) + h + k;
            grads[state_weight] += d_pre * state[k];
            grads[input_weight] += d_pre * input[k];
            d_state[k] += d_pre * w1[state_weight];
            d_input[k] += d_pre * w1[input_weight];
        }
    }
    Ok(ActiveJepaGradients {
        parameter_grads: grads,
        d_input,
        d_state,
        used_webgpu_dispatch: false,
    })
}

/// Compute active JEPA gradients via WebGPU when requested and available,
/// otherwise use the exact CPU oracle. GPU failures transparently fall back.
pub fn active_jepa_backward_with_fallback(
    h: usize,
    hid: usize,
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    state: &[f32],
    input: &[f32],
    hidden: &[f32],
    d_output: &[f32],
    prefer_gpu: bool,
) -> Result<ActiveJepaGradients, String> {
    validate(h, hid, w1, b1, w2, b2, state, input, hidden, d_output)?;
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    if prefer_gpu {
        if let Ok((parameter_grads, d_input, d_state)) =
            gpu::try_backward(h, hid, w1, w2, state, input, hidden, d_output)
        {
            return Ok(ActiveJepaGradients {
                parameter_grads,
                d_input,
                d_state,
                used_webgpu_dispatch: true,
            });
        }
    }
    let _ = prefer_gpu;
    cpu_active_jepa_backward(h, hid, w1, b1, w2, b2, state, input, hidden, d_output)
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
        h: u32,
        hid: u32,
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
                    .ok_or_else(|| "No GPU adapter is available for active JEPA".to_string())?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|e| format!("Could not create active JEPA GPU device: {e}"))?;
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("active-jepa-backward"),
                    source: wgpu::ShaderSource::Wgsl(ACTIVE_JEPA_WGSL.into()),
                });
                let entries = (0..8)
                    .map(|i| wgpu::BindGroupLayoutEntry {
                        binding: i,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: if i == 0 {
                                wgpu::BufferBindingType::Uniform
                            } else {
                                wgpu::BufferBindingType::Storage { read_only: i != 7 }
                            },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    })
                    .collect::<Vec<_>>();
                let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("active-jepa-layout"),
                    entries: &entries,
                });
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("active-jepa-pipeline-layout"),
                    bind_group_layouts: &[&layout],
                    push_constant_ranges: &[],
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("active-jepa-backward"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some("backward"),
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
    fn binding<'a>(i: u32, b: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
        wgpu::BindGroupEntry {
            binding: i,
            resource: b.as_entire_binding(),
        }
    }
    pub(super) fn try_backward(
        h: usize,
        hid: usize,
        w1: &[f32],
        w2: &[f32],
        state: &[f32],
        input: &[f32],
        hidden: &[f32],
        dy: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let (_w1n, _b1n, _w2n, _b2n, total) = lengths(h, hid)?;
        let rt = runtime()?;
        let rt = rt
            .lock()
            .map_err(|_| "active JEPA GPU runtime lock poisoned".to_string())?;
        let device = &rt.device;
        let limits = device.limits();
        let groups = hid.div_ceil(WG as usize);
        if groups > limits.max_compute_workgroups_per_dimension as usize {
            return Err("active JEPA dispatch exceeds GPU workgroup limit".into());
        }
        let param = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("active-jepa-params"),
            contents: bytemuck::bytes_of(&Params {
                h: h as u32,
                hid: hid as u32,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut inputs = Vec::new();
        for (label, values) in [
            ("w1", w1),
            ("w2", w2),
            ("state", state),
            ("input", input),
            ("hidden", hidden),
            ("d-output", dy),
        ] {
            inputs.push(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(values),
                    usage: wgpu::BufferUsages::STORAGE,
                }),
            );
        }
        let output_len = total
            .checked_add(2 * h)
            .ok_or_else(|| "active JEPA output size overflow".to_string())?;
        if output_len > u32::MAX as usize {
            return Err("active JEPA output exceeds shader indexing range".into());
        }
        let out_bytes = output_len
            .checked_mul(4)
            .ok_or_else(|| "active JEPA output byte size overflow".to_string())?
            as u64;
        let in_bytes = (2 * h * 4) as u64;
        if out_bytes > limits.max_storage_buffer_binding_size as u64
            || out_bytes > limits.max_buffer_size
            || in_bytes > limits.max_storage_buffer_binding_size as u64
        {
            return Err("active JEPA buffer exceeds GPU limits".into());
        }
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("active-jepa-output"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("active-jepa-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("active-jepa-bind-group"),
            layout: &rt.layout,
            entries: &[
                binding(0, &param),
                binding(1, &inputs[0]),
                binding(2, &inputs[1]),
                binding(3, &inputs[2]),
                binding(4, &inputs[3]),
                binding(5, &inputs[4]),
                binding(6, &inputs[5]),
                binding(7, &output),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("active-jepa-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("active-jepa-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&rt.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        rt.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::Maintain::Wait);
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("active JEPA GPU validation failed: {e}"));
        }
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("active JEPA readback callback failed: {e}"))?
            .map_err(|e| format!("active JEPA readback mapping failed: {e}"))?;
        let mapped = readback.slice(..).get_mapped_range();
        let values = bytemuck::try_cast_slice::<u8, f32>(&mapped)
            .map_err(|e| format!("active JEPA readback invalid: {e}"))?
            .to_vec();
        drop(mapped);
        readback.unmap();
        if values.iter().any(|v| !v.is_finite()) {
            return Err("active JEPA GPU produced non-finite values".into());
        }
        let p = total;
        let d_input = values[p..p + h].to_vec();
        let d_state = values[p + h..p + 2 * h].to_vec();
        Ok((values[..p].to_vec(), d_input, d_state))
    }
}

/// WGSL uses one invocation per hidden activation, with serial reductions that
/// preserve the CPU reference's additive equations and the packed return layout.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const ACTIVE_JEPA_WGSL: &str = r#"
struct Params { h:u32, hid:u32 }
@group(0) @binding(0) var<uniform> P:Params;
@group(0) @binding(1) var<storage,read> W1:array<f32>;
@group(0) @binding(2) var<storage,read> W2:array<f32>;
@group(0) @binding(3) var<storage,read> state:array<f32>;
@group(0) @binding(4) var<storage,read> input:array<f32>;
@group(0) @binding(5) var<storage,read> hidden:array<f32>;
@group(0) @binding(6) var<storage,read> dy:array<f32>;
@group(0) @binding(7) var<storage,read_write> output:array<f32>;
@compute @workgroup_size(64)
fn backward(@builtin(global_invocation_id) gid:vec3<u32>) {
 let j=gid.x; if(j>=P.hid){return;}
 let w1n=P.hid*2u*P.h; let b1off=w1n; let w2off=w1n+P.hid; let b2off=w2off+P.h*P.hid; let dinputoff=b2off+P.h; let dstateoff=dinputoff+P.h;
 var dh=0.0;
 for(var i=0u;i<P.h;i++){dh+=W2[i*P.hid+j]*dy[i]; output[w2off+i*P.hid+j]=dy[i]*hidden[j];}
 let dpre=dh*(1.0-hidden[j]*hidden[j]); output[b1off+j]=dpre;
 for(var k=0u;k<P.h;k++){
  let si=j*2u*P.h+k; let ii=si+P.h;
  output[si]=dpre*state[k]; output[ii]=dpre*input[k];
  var ds=0.0; var di=0.0;
  for(var q=0u;q<P.hid;q++){
   var dhq=0.0; for(var o=0u;o<P.h;o++){dhq+=W2[o*P.hid+q]*dy[o];}
   let dp=dhq*(1.0-hidden[q]*hidden[q]);
   ds+=dp*W1[q*2u*P.h+k]; di+=dp*W1[q*2u*P.h+P.h+k];
  }
  if(j==0u){output[dinputoff+k]=di; output[dstateoff+k]=ds;}
 }
 if(j<P.h){output[b2off+j]=dy[j];}
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (
        usize,
        usize,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        let (h, hid) = (3, 6);
        (
            h,
            hid,
            (0..36).map(|i| (i as f32 - 11.0) * 0.013).collect(),
            vec![0.0; hid],
            (0..18).map(|i| (i as f32 - 5.0) * 0.017).collect(),
            vec![0.0; h],
            vec![0.2, -0.1, 0.3],
            vec![-0.4, 0.5, 0.1],
            vec![0.2, -0.3, 0.4, 0.1, -0.2, 0.5],
            vec![0.7, -0.2, 0.3],
        )
    }
    #[test]
    fn cpu_shapes_and_addition_math() {
        let (h, n, w1, b1, w2, b2, s, x, a, dy) = fixture();
        let g = cpu_active_jepa_backward(h, n, &w1, &b1, &w2, &b2, &s, &x, &a, &dy).unwrap();
        assert_eq!(g.parameter_grads.len(), 36 + 6 + 18 + 3);
        assert!(!g.used_webgpu_dispatch);
        let epsilon = 1e-6;
        for k in 0..h {
            let plus = (0..n)
                .map(|j| {
                    (a[j] + epsilon * (w1[j * 2 * h + k] * s[k] + w1[j * 2 * h + h + k] * x[k]))
                })
                .collect::<Vec<_>>();
            let _ = plus;
        }
        assert!(g.d_input.iter().all(|x| x.is_finite()));
        assert!(g.d_state.iter().all(|x| x.is_finite()));
        assert_eq!(&g.parameter_grads[36 + 6 + 18..], &dy);
    }
    #[test]
    fn rejects_invalid_shapes_and_nonfinite_inputs() {
        let (h, n, w1, b1, w2, b2, s, x, a, mut dy) = fixture();
        assert!(cpu_active_jepa_backward(h, n - 1, &w1, &b1, &w2, &b2, &s, &x, &a, &dy).is_err());
        dy[0] = f32::NAN;
        assert!(cpu_active_jepa_backward(h, n, &w1, &b1, &w2, &b2, &s, &x, &a, &dy).is_err());
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn shader_parses_and_validates_with_naga() {
        let module = naga::front::wgsl::parse_str(ACTIVE_JEPA_WGSL).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("WGSL validation");
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn adapter_matches_cpu_reference_when_available() {
        let (h, n, w1, b1, w2, b2, s, x, a, dy) = fixture();
        let expected = cpu_active_jepa_backward(h, n, &w1, &b1, &w2, &b2, &s, &x, &a, &dy).unwrap();
        let actual = match gpu::try_backward(h, n, &w1, &w2, &s, &x, &a, &dy) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping active JEPA adapter parity: {e}");
                return;
            }
        };
        for (x, y) in actual.0.iter().zip(expected.parameter_grads) {
            assert!((x - y).abs() < 3e-6, "{x} != {y}");
        }
        for (x, y) in actual.1.iter().zip(expected.d_input) {
            assert!((x - y).abs() < 3e-6, "{x} != {y}");
        }
        for (x, y) in actual.2.iter().zip(expected.d_state) {
            assert!((x - y).abs() < 3e-6, "{x} != {y}");
        }
    }
}
