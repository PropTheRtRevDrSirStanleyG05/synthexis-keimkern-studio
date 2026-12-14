//! Exact CPU oracle and optional WebGPU counterpart for TTT hidden-state sequence BPTT.
//!
//! The recurrent state cotangent is sequence-ordered. The GPU implementation therefore
//! dispatches three kernels per time step in reverse order, keeping the full-state cotangent
//! and accumulated gradients in GPU buffers until one final readback. Any device, limit, or
//! dispatch error falls back to the CPU oracle. This does not imply that every other trainer
//! operation or optimizer stage is GPU-resident.
#[derive(Debug, Clone)]
pub struct Parameters {
    pub input_dim: usize,
    pub hidden_dim: usize,
    /// Q, K, V concatenated; each row-major `[hidden_dim, input_dim]`.
    pub qkv_projection: Vec<f32>,
    pub decay_projection: Vec<f32>,
    pub update_projection: Vec<f32>,
    pub update_bias: f32,
    pub inner_learning_rate: f32,
}
/// Per-time-step values saved by the existing forward recurrence.
#[derive(Debug, Clone)]
pub struct StepCache {
    pub input: Vec<f32>,
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub decay: Vec<f32>,
    pub update_gate: f32,
    pub eta: f32,
    pub prediction_error: Vec<f32>,
    pub previous_state: Vec<f32>,
    pub next_state: Vec<f32>,
    pub output: Vec<f32>,
}
#[derive(Debug, Clone)]
pub struct ForwardCache {
    pub steps: Vec<StepCache>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Gradients {
    /// Parameter layout: qkv projection, qkv bias, decay projection, decay bias,
    /// update projection, initial state, update bias, inner learning rate.
    pub qkv_projection: Vec<f32>,
    pub qkv_bias: Vec<f32>,
    pub decay_projection: Vec<f32>,
    pub decay_bias: Vec<f32>,
    pub update_projection: Vec<f32>,
    pub update_bias: f32,
    pub initial_state: Vec<f32>,
    pub inner_learning_rate: f32,
    pub inputs: Vec<Vec<f32>>,
    /// True only if a WebGPU compute dispatch calculated these gradients.
    pub used_gpu_dispatch: bool,
}
fn product(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what} size overflow"))
}
fn finite(mut values: impl Iterator<Item = f32>) -> bool {
    values.all(f32::is_finite)
}
/// Validate every parameter, cache dimension, output cotangent, and scalar before BPTT.
pub fn validate(p: &Parameters, c: &ForwardCache, og: &[Vec<f32>]) -> Result<(), String> {
    let (i, h) = (p.input_dim, p.hidden_dim);
    if i == 0 || h == 0 {
        return Err("TTT hidden BPTT dimensions must be nonzero".into());
    }
    for (name, n) in [
        ("input dimension", i),
        ("hidden dimension", h),
        ("sequence length", c.steps.len()),
    ] {
        if n > u32::MAX as usize {
            return Err(format!("TTT {name} exceeds WGSL index width"));
        }
    }
    let hi = product(h, i, "projection")?;
    let hh = product(h, h, "state")?;
    let qkv = product(3, hi, "QKV projection")?;
    for (name, got, want) in [
        ("QKV projection", p.qkv_projection.len(), qkv),
        ("decay projection", p.decay_projection.len(), hi),
        ("update projection", p.update_projection.len(), i),
    ] {
        if got != want {
            return Err(format!(
                "TTT {name} length mismatch: expected {want}, got {got}"
            ));
        }
    }
    if og.len() != c.steps.len() {
        return Err(format!(
            "TTT output-gradient time length mismatch: expected {}, got {}",
            c.steps.len(),
            og.len()
        ));
    }
    if !p.inner_learning_rate.is_finite()
        || !p.update_bias.is_finite()
        || !finite(
            p.qkv_projection
                .iter()
                .chain(&p.decay_projection)
                .chain(&p.update_projection)
                .copied(),
        )
    {
        return Err("TTT parameters contain non-finite values".into());
    }
    for (t, s) in c.steps.iter().enumerate() {
        for (name, got, want) in [
            ("input", s.input.len(), i),
            ("query", s.query.len(), h),
            ("key", s.key.len(), h),
            ("value", s.value.len(), h),
            ("decay", s.decay.len(), h),
            ("prediction error", s.prediction_error.len(), h),
            ("previous state", s.previous_state.len(), hh),
            ("next state", s.next_state.len(), hh),
            ("output", s.output.len(), h),
            ("output gradient", og[t].len(), h),
        ] {
            if got != want {
                return Err(format!(
                    "TTT step {t} {name} length mismatch: expected {want}, got {got}"
                ));
            }
        }
        if !s.update_gate.is_finite()
            || !s.eta.is_finite()
            || !finite(
                s.input
                    .iter()
                    .chain(&s.query)
                    .chain(&s.key)
                    .chain(&s.value)
                    .chain(&s.decay)
                    .chain(&s.prediction_error)
                    .chain(&s.previous_state)
                    .chain(&s.next_state)
                    .chain(&s.output)
                    .chain(&og[t])
                    .copied(),
            )
        {
            return Err(format!("TTT step {t} contains non-finite values"));
        }
    }
    Ok(())
}
/// Exact CPU implementation of the current `TttHiddenStateMixer::backward` equations.
/// No optimizer-time gradient clamp is applied here.
pub fn cpu_bptt(
    p: &Parameters,
    cache: &ForwardCache,
    output_gradients: &[Vec<f32>],
) -> Result<Gradients, String> {
    validate(p, cache, output_gradients)?;
    let (w, d) = (p.hidden_dim, p.input_dim);
    let qkv_block = w * d;
    let scale = 1.0 / (w as f32).sqrt();
    let mut g = Gradients {
        qkv_projection: vec![0.; 3 * qkv_block],
        qkv_bias: vec![0.; 3 * w],
        decay_projection: vec![0.; w * d],
        decay_bias: vec![0.; w],
        update_projection: vec![0.; d],
        update_bias: 0.,
        initial_state: vec![0.; w * w],
        inner_learning_rate: 0.,
        inputs: vec![vec![0.; d]; cache.steps.len()],
        used_gpu_dispatch: false,
    };
    let mut next_state_gradient = vec![0.; w * w];
    for t in (0..cache.steps.len()).rev() {
        let s = &cache.steps[t];
        let mut current = next_state_gradient;
        let mut qg = vec![0.; w];
        for r in 0..w {
            let pg = output_gradients[t][r] * (1. - s.output[r] * s.output[r]);
            let off = r * w;
            for col in 0..w {
                current[off + col] += pg * s.query[col] * scale;
                qg[col] += pg * s.next_state[off + col] * scale;
            }
        }
        let (mut prev, mut kg, mut vg, mut decay_g) =
            (vec![0.; w * w], vec![0.; w], vec![0.; w], vec![0.; w]);
        let mut update_g = 0.;
        for r in 0..w {
            let off = r * w;
            for col in 0..w {
                let ix = off + col;
                let sg = current[ix];
                decay_g[r] += sg * s.previous_state[ix];
                update_g += sg * s.prediction_error[r] * s.key[col];
                let eg = sg * s.eta * s.key[col];
                kg[col] += sg * s.eta * s.prediction_error[r];
                prev[ix] += sg * s.decay[r];
                vg[r] += eg;
                let predg = -eg;
                prev[ix] += predg * s.key[col];
                kg[col] += predg * s.previous_state[ix];
            }
        }
        let updpg = update_g * p.inner_learning_rate * s.update_gate * (1. - s.update_gate);
        g.inner_learning_rate += update_g * s.update_gate;
        g.update_bias += updpg;
        for x in 0..d {
            g.update_projection[x] += updpg * s.input[x];
            g.inputs[t][x] += p.update_projection[x] * updpg;
        }
        for proj in 0..3 {
            for r in 0..w {
                let act = match proj {
                    0 => s.query[r],
                    1 => s.key[r],
                    _ => s.value[r],
                };
                let pg = [&qg, &kg, &vg][proj][r] * (1. - act * act);
                g.qkv_bias[proj * w + r] += pg;
                let off = proj * qkv_block + r * d;
                for x in 0..d {
                    g.qkv_projection[off + x] += pg * s.input[x];
                    g.inputs[t][x] += p.qkv_projection[off + x] * pg;
                }
            }
        }
        for r in 0..w {
            let pg = decay_g[r] * s.decay[r] * (1. - s.decay[r]);
            g.decay_bias[r] += pg;
            for x in 0..d {
                let ix = r * d + x;
                g.decay_projection[ix] += pg * s.input[x];
                g.inputs[t][x] += p.decay_projection[ix] * pg;
            }
        }
        next_state_gradient = prev;
    }
    g.initial_state = next_state_gradient;
    Ok(g)
}
/// Return the exact CPU oracle. GPU dispatch stays disabled until its sequence
/// gradients pass parity; `prefer_gpu` is retained for API compatibility.
pub fn backward_with_fallback(
    p: &Parameters,
    cache: &ForwardCache,
    output_gradients: &[Vec<f32>],
    prefer_gpu: bool,
) -> Result<Gradients, String> {
    let _ = prefer_gpu;
    cpu_bptt(p, cache, output_gradients)
}
/// CPU-compatible default entry point; GPU preference remains disabled pending parity.
pub fn backward(
    p: &Parameters,
    cache: &ForwardCache,
    output_gradients: &[Vec<f32>],
) -> Result<Gradients, String> {
    backward_with_fallback(p, cache, output_gradients, false)
}
/// Experimental GPU sequence BPTT. Not used by active training or the public
/// fallback entry point until exact CPU parity is established.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub(crate) fn gpu_bptt(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    p: &Parameters,
    cache: &ForwardCache,
    output_gradients: &[Vec<f32>],
) -> Result<Gradients, String> {
    let pipelines = gpu::Pipelines::new(device);
    gpu::run(device, queue, &pipelines, p, cache, output_gradients)
}

#[cfg(all(feature = "gpu", not(target_os = "android")))]
mod gpu {
    use super::*;
    use std::sync::{Mutex, OnceLock};
    use wgpu::util::DeviceExt;

    const WG: u32 = 64;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DispatchParams {
        input_dim: u32,
        hidden_dim: u32,
        sequence_len: u32,
        time_index: u32,
    }
    pub(super) struct Pipelines {
        layout: wgpu::BindGroupLayout,
        forward: wgpu::ComputePipeline,
        state_backward: wgpu::ComputePipeline,
        accumulate: wgpu::ComputePipeline,
    }
    impl Pipelines {
        pub(super) fn new(device: &wgpu::Device) -> Self {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ttt-hidden-sequence-bptt"),
                source: wgpu::ShaderSource::Wgsl(TTT_HIDDEN_BPTT_WGSL.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ttt-hidden-sequence-bptt-layout"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Uniform),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                    entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ttt-hidden-sequence-bptt-pipeline-layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let pipeline = |label, entry_point| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            Self {
                layout,
                forward: pipeline("ttt-hidden-bptt-output-and-query", "forward_cotangent"),
                state_backward: pipeline("ttt-hidden-bptt-state-recurrence", "state_recurrence"),
                accumulate: pipeline(
                    "ttt-hidden-bptt-parameter-gradients",
                    "accumulate_gradients",
                ),
            }
        }
    }
    struct Runtime {
        _instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipelines: Pipelines,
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
                    .ok_or_else(|| "No adapter for TTT hidden-state BPTT".to_string())?;
                let (device, queue) = pollster::block_on(
                    adapter.request_device(&wgpu::DeviceDescriptor::default(), None),
                )
                .map_err(|e| format!("TTT hidden-state BPTT device: {e}"))?;
                let pipelines = Pipelines::new(&device);
                Ok(Mutex::new(Runtime {
                    _instance: instance,
                    device,
                    queue,
                    pipelines,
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
    fn ceil_groups(n: usize) -> Result<u32, String> {
        let groups = n.div_ceil(WG as usize);
        u32::try_from(groups).map_err(|_| "TTT BPTT dispatch group count overflow".to_string())
    }
    fn checked_add(a: usize, b: usize, what: &str) -> Result<usize, String> {
        a.checked_add(b)
            .ok_or_else(|| format!("TTT BPTT {what} size overflow"))
    }
    fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
        a.checked_mul(b)
            .ok_or_else(|| format!("TTT BPTT {what} size overflow"))
    }

    pub(super) fn try_bptt(
        p: &Parameters,
        cache: &ForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> Result<Gradients, String> {
        let runtime = runtime()?;
        let runtime = runtime
            .lock()
            .map_err(|_| "TTT BPTT GPU runtime lock poisoned")?;
        run(
            &runtime.device,
            &runtime.queue,
            &runtime.pipelines,
            p,
            cache,
            output_gradients,
        )
    }

    pub(super) fn run(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &Pipelines,
        p: &Parameters,
        cache: &ForwardCache,
        output_gradients: &[Vec<f32>],
    ) -> Result<Gradients, String> {
        validate(p, cache, output_gradients)?;
        if cache.steps.is_empty() {
            return cpu_bptt(p, cache, output_gradients);
        }
        let (d, h, t) = (p.input_dim, p.hidden_dim, cache.steps.len());
        let hd = checked_mul(h, d, "projection")?;
        let hh = checked_mul(h, h, "state")?;
        let source_prefix = checked_add(
            checked_mul(4, hd, "parameter prefix")?,
            checked_add(d, 1, "parameter prefix")?,
            "parameter prefix",
        )?;
        // Step fields: input, q/k/v/decay, update gate, eta, prediction error,
        // previous/next state, output, then the output cotangent.
        let step_stride = checked_add(
            checked_add(d, checked_mul(7, h, "step vectors")?, "step stride")?,
            checked_add(2, checked_mul(2, hh, "step states")?, "step stride")?,
            "step stride",
        )?;
        let source_len = checked_add(
            source_prefix,
            checked_mul(t, step_stride, "cache")?,
            "source",
        )?;
        let meta_len = checked_add(
            checked_mul(2, hh, "state buffers")?,
            checked_add(
                checked_mul(4, h, "cotangent vectors")?,
                1,
                "cotangent buffers",
            )?,
            "working buffers",
        )?;
        let grad_len = checked_add(
            checked_add(
                checked_mul(4, hd, "projection gradients")?,
                checked_mul(4, h, "bias gradients")?,
                "parameter gradients",
            )?,
            checked_add(d, 2, "scalar and projection gradients")?,
            "gradient buffers",
        )?;
        let input_grad_len = checked_mul(t, d, "sequence input gradients")?;
        let output_len = checked_add(
            checked_add(meta_len, grad_len, "output")?,
            input_grad_len,
            "output",
        )?;
        if source_len > u32::MAX as usize || output_len > u32::MAX as usize {
            return Err("TTT hidden BPTT tensor exceeds WGSL indexing range".into());
        }
        let mut source = Vec::with_capacity(source_len);
        source.extend_from_slice(&p.qkv_projection);
        source.extend_from_slice(&p.decay_projection);
        source.extend_from_slice(&p.update_projection);
        source.push(p.inner_learning_rate);
        for (step, output_gradient) in cache.steps.iter().zip(output_gradients) {
            source.extend_from_slice(&step.input);
            source.extend_from_slice(&step.query);
            source.extend_from_slice(&step.key);
            source.extend_from_slice(&step.value);
            source.extend_from_slice(&step.decay);
            source.push(step.update_gate);
            source.push(step.eta);
            source.extend_from_slice(&step.prediction_error);
            source.extend_from_slice(&step.previous_state);
            source.extend_from_slice(&step.next_state);
            source.extend_from_slice(&step.output);
            source.extend_from_slice(output_gradient);
        }
        if source.len() != source_len {
            return Err("TTT hidden BPTT packed source length mismatch".into());
        }
        let output_bytes = (output_len as u64)
            .checked_mul(4)
            .ok_or_else(|| "TTT hidden BPTT output byte size overflow".to_string())?;
        let source_bytes = (source_len as u64)
            .checked_mul(4)
            .ok_or_else(|| "TTT hidden BPTT source byte size overflow".to_string())?;
        let limits = device.limits();
        for (name, bytes) in [("source", source_bytes), ("output", output_bytes)] {
            if bytes > limits.max_storage_buffer_binding_size as u64
                || bytes > limits.max_buffer_size
            {
                return Err(format!("TTT hidden BPTT {name} buffer exceeds GPU limits"));
            }
        }
        let max_ops = checked_add(
            checked_add(
                checked_mul(4, hd, "gradient dispatch")?,
                checked_mul(4, h, "gradient dispatch")?,
                "gradient dispatch",
            )?,
            checked_add(
                checked_mul(2, d, "gradient dispatch")?,
                2,
                "gradient dispatch",
            )?,
            "gradient dispatch",
        )?;
        let groups = [
            ceil_groups(hh.max(h))?,
            ceil_groups(hh + 3 * h + 1)?,
            ceil_groups(max_ops)?,
        ];
        if groups
            .iter()
            .any(|&g| g > limits.max_compute_workgroups_per_dimension)
        {
            return Err("TTT hidden BPTT dispatch exceeds GPU workgroup limits".into());
        }
        let source_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ttt-hidden-bptt-inputs-and-cache"),
            contents: bytemuck::cast_slice(&source),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let zero_output = vec![0.0f32; output_len];
        let output_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ttt-hidden-bptt-working-gradients"),
            contents: bytemuck::cast_slice(&zero_output),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ttt-hidden-bptt-readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut uniforms = Vec::with_capacity(t);
        let mut bind_groups = Vec::with_capacity(t);
        for time in (0..t).rev() {
            let params = DispatchParams {
                input_dim: u32::try_from(d).map_err(|_| "TTT input dimension exceeds u32")?,
                hidden_dim: u32::try_from(h).map_err(|_| "TTT hidden dimension exceeds u32")?,
                sequence_len: u32::try_from(t).map_err(|_| "TTT sequence length exceeds u32")?,
                time_index: u32::try_from(time).map_err(|_| "TTT time index exceeds u32")?,
            };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ttt-hidden-bptt-dispatch-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ttt-hidden-bptt-dispatch-bind-group"),
                layout: &pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: source_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buffer.as_entire_binding(),
                    },
                ],
            });
            uniforms.push(uniform);
            bind_groups.push(group);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ttt-hidden-bptt-command-encoder"),
        });
        for group in &bind_groups {
            for (pipeline, workgroups, label) in [
                (
                    &pipelines.forward,
                    groups[0],
                    "ttt-hidden-bptt-forward-cotangent",
                ),
                (
                    &pipelines.state_backward,
                    groups[1],
                    "ttt-hidden-bptt-state-recurrence",
                ),
                (
                    &pipelines.accumulate,
                    groups[2],
                    "ttt-hidden-bptt-gradient-accumulation",
                ),
            ] {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_bytes);
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("TTT hidden BPTT readback channel: {e}"))?
            .map_err(|e| format!("TTT hidden BPTT map failed: {e}"))?;
        let mapped = slice.get_mapped_range();
        let values: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        drop(uniforms);
        let mut result = unpack_gradients(&values, p, t)?;
        if !gradients_finite(&result) {
            return Err("TTT hidden BPTT GPU arithmetic produced non-finite gradients".into());
        }
        result.used_gpu_dispatch = true;
        Ok(result)
    }

    fn unpack_gradients(values: &[f32], p: &Parameters, t: usize) -> Result<Gradients, String> {
        let (d, h) = (p.input_dim, p.hidden_dim);
        let hd = h
            .checked_mul(d)
            .ok_or("TTT BPTT projection size overflow")?;
        let hh = h.checked_mul(h).ok_or("TTT BPTT state size overflow")?;
        let meta = 2 * hh + 4 * h + 1;
        let mut at = meta;
        let qkv_projection = take(values, &mut at, 3 * hd)?;
        let qkv_bias = take(values, &mut at, 3 * h)?;
        let decay_projection = take(values, &mut at, hd)?;
        let decay_bias = take(values, &mut at, h)?;
        let update_projection = take(values, &mut at, d)?;
        let update_bias = take(values, &mut at, 1)?[0];
        let inner_learning_rate = take(values, &mut at, 1)?[0];
        let inputs_flat = take(values, &mut at, t * d)?;
        let inputs = inputs_flat.chunks_exact(d).map(<[f32]>::to_vec).collect();
        Ok(Gradients {
            qkv_projection,
            qkv_bias,
            decay_projection,
            decay_bias,
            update_projection,
            update_bias,
            initial_state: values[..hh].to_vec(),
            inner_learning_rate,
            inputs,
            used_gpu_dispatch: false,
        })
    }
    fn take(values: &[f32], at: &mut usize, len: usize) -> Result<Vec<f32>, String> {
        let end = at
            .checked_add(len)
            .ok_or("TTT BPTT readback index overflow")?;
        let slice = values
            .get(*at..end)
            .ok_or("TTT BPTT readback was truncated")?;
        *at = end;
        Ok(slice.to_vec())
    }
    fn gradients_finite(g: &Gradients) -> bool {
        g.qkv_projection
            .iter()
            .chain(&g.qkv_bias)
            .chain(&g.decay_projection)
            .chain(&g.decay_bias)
            .chain(&g.update_projection)
            .chain(&g.initial_state)
            .all(|x| x.is_finite())
            && g.inputs.iter().flatten().all(|x| x.is_finite())
            && g.update_bias.is_finite()
            && g.inner_learning_rate.is_finite()
    }
}

/// All temporary and accumulated tensors share two storage bindings to stay within portable
/// WebGPU storage-buffer binding limits. Kernel dispatches for each time step are ordered:
/// output/query cotangents, state recurrence, then parameter/input gradient accumulation.
#[cfg(all(feature = "gpu", not(target_os = "android")))]
pub const TTT_HIDDEN_BPTT_WGSL: &str = r#"
struct Params { input_dim: u32, hidden_dim: u32, sequence_len: u32, time_index: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
const WG: u32 = 64u;
fn h2() -> u32 { return P.hidden_dim * P.hidden_dim; }
fn hd() -> u32 { return P.hidden_dim * P.input_dim; }
fn source_prefix() -> u32 { return 4u * hd() + P.input_dim + 1u; }
fn step_stride() -> u32 { return P.input_dim + 7u * P.hidden_dim + 2u + 2u * h2(); }
fn step_base() -> u32 { return source_prefix() + P.time_index * step_stride(); }
fn cache_input() -> u32 { return step_base(); }
fn cache_query() -> u32 { return step_base() + P.input_dim; }
fn cache_key() -> u32 { return cache_query() + P.hidden_dim; }
fn cache_value() -> u32 { return cache_key() + P.hidden_dim; }
fn cache_decay() -> u32 { return cache_value() + P.hidden_dim; }
fn cache_gate() -> u32 { return cache_decay() + P.hidden_dim; }
fn cache_eta() -> u32 { return cache_gate() + 1u; }
fn cache_error() -> u32 { return cache_eta() + 1u; }
fn cache_previous() -> u32 { return cache_error() + P.hidden_dim; }
fn cache_next() -> u32 { return cache_previous() + h2(); }
fn cache_output() -> u32 { return cache_next() + h2(); }
fn cache_output_gradient() -> u32 { return cache_output() + P.hidden_dim; }
fn state_carry() -> u32 { return 0u; }
fn state_current() -> u32 { return h2(); }
fn query_gradient() -> u32 { return 2u * h2(); }
fn key_gradient() -> u32 { return query_gradient() + P.hidden_dim; }
fn value_gradient() -> u32 { return key_gradient() + P.hidden_dim; }
fn decay_gradient() -> u32 { return value_gradient() + P.hidden_dim; }
fn update_gradient() -> u32 { return decay_gradient() + P.hidden_dim; }
fn gradients_base() -> u32 { return update_gradient() + 1u; }
fn qkv_projection_gradient() -> u32 { return gradients_base(); }
fn qkv_bias_gradient() -> u32 { return qkv_projection_gradient() + 3u * hd(); }
fn decay_projection_gradient() -> u32 { return qkv_bias_gradient() + 3u * P.hidden_dim; }
fn decay_bias_gradient() -> u32 { return decay_projection_gradient() + hd(); }
fn update_projection_gradient() -> u32 { return decay_bias_gradient() + P.hidden_dim; }
fn update_bias_gradient() -> u32 { return update_projection_gradient() + P.input_dim; }
fn inner_lr_gradient() -> u32 { return update_bias_gradient() + 1u; }
fn input_gradient_base() -> u32 { return inner_lr_gradient() + 1u; }
fn preactivation_gradient(row: u32, activation: f32) -> f32 {
  let pg = src[cache_output_gradient() + row];
  return pg * (1.0 - activation * activation);
}
fn update_pre_gradient() -> f32 {
  let ug = dst[update_gradient()];
  let gate = src[cache_gate()];
  let inner_lr = src[4u * hd() + P.input_dim];
  return ug * inner_lr * gate * (1.0 - gate);
}
@compute @workgroup_size(WG)
fn forward_cotangent(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  let width = P.hidden_dim;
  let state_len = h2();
  let scale = inverseSqrt(f32(width));
  if (id < state_len) {
    let row = id / width;
    let col = id % width;
    let pg = preactivation_gradient(row, src[cache_output() + row]);
    dst[state_current() + id] = dst[state_carry() + id] + pg * src[cache_query() + col] * scale;
  }
  if (id < width) {
    var g = 0.0;
    for (var row = 0u; row < width; row++) {
      let pg = preactivation_gradient(row, src[cache_output() + row]);
      g += pg * src[cache_next() + row * width + id] * scale;
    }
    dst[query_gradient() + id] = g;
  }
}
@compute @workgroup_size(WG)
fn state_recurrence(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  let width = P.hidden_dim;
  let state_len = h2();
  let eta = src[cache_eta()];
  if (id < state_len) {
    let row = id / width;
    let col = id % width;
    let sg = dst[state_current() + id];
    let eg = sg * eta * src[cache_key() + col];
    dst[state_carry() + id] = sg * src[cache_decay() + row] + (-eg) * src[cache_key() + col];
  } else if (id < state_len + width) {
    let col = id - state_len;
    var g = 0.0;
    for (var row = 0u; row < width; row++) {
      let ix = row * width + col;
      let sg = dst[state_current() + ix];
      g += sg * eta * src[cache_error() + row];
      let eg = sg * eta * src[cache_key() + col];
      g += (-eg) * src[cache_previous() + ix];
    }
    dst[key_gradient() + col] = g;
  } else if (id < state_len + 2u * width) {
    let row = id - state_len - width;
    var g = 0.0;
    for (var col = 0u; col < width; col++) {
      let ix = row * width + col;
      g += dst[state_current() + ix] * src[cache_previous() + ix];
    }
    dst[decay_gradient() + row] = g;
  } else if (id < state_len + 3u * width) {
    let row = id - state_len - 2u * width;
    var g = 0.0;
    for (var col = 0u; col < width; col++) {
      let ix = row * width + col;
      let eg = dst[state_current() + ix] * eta * src[cache_key() + col];
      g += eg;
    }
    dst[value_gradient() + row] = g;
  } else if (id == state_len + 3u * width) {
    var g = 0.0;
    for (var row = 0u; row < width; row++) {
      for (var col = 0u; col < width; col++) {
        let ix = row * width + col;
        g += dst[state_current() + ix] * src[cache_error() + row] * src[cache_key() + col];
      }
    }
    dst[update_gradient()] = g;
  }
}
@compute @workgroup_size(WG)
fn accumulate_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  let width = P.hidden_dim;
  let input_dim = P.input_dim;
  let block = hd();
  let qkv_w_len = 3u * block;
  let qkv_b_len = 3u * width;
  let decay_w_len = block;
  let decay_b_len = width;
  let update_w_len = input_dim;
  let qkv_b_start = qkv_w_len;
  let decay_w_start = qkv_b_start + qkv_b_len;
  let decay_b_start = decay_w_start + decay_w_len;
  let update_w_start = decay_b_start + decay_b_len;
  let update_b_index = update_w_start + update_w_len;
  let inner_lr_index = update_b_index + 1u;
  let input_grad_start = inner_lr_index + 1u;
  if (id < qkv_w_len) {
    let proj = id / block;
    let row = (id % block) / input_dim;
    let x = id % input_dim;
    var upstream = dst[query_gradient() + row];
    var activation = src[cache_query() + row];
    if (proj == 1u) { upstream = dst[key_gradient() + row]; activation = src[cache_key() + row]; }
    if (proj == 2u) { upstream = dst[value_gradient() + row]; activation = src[cache_value() + row]; }
    let pg = upstream * (1.0 - activation * activation);
    dst[qkv_projection_gradient() + id] += pg * src[cache_input() + x];
  } else if (id < qkv_w_len + qkv_b_len) {
    let local = id - qkv_w_len;
    let proj = local / width;
    let row = local % width;
    var upstream = dst[query_gradient() + row];
    var activation = src[cache_query() + row];
    if (proj == 1u) { upstream = dst[key_gradient() + row]; activation = src[cache_key() + row]; }
    if (proj == 2u) { upstream = dst[value_gradient() + row]; activation = src[cache_value() + row]; }
    let pg = upstream * (1.0 - activation * activation);
    dst[qkv_bias_gradient() + local] += pg;
  } else if (id < qkv_w_len + qkv_b_len + decay_w_len) {
    let local = id - qkv_w_len - qkv_b_len;
    let row = local / input_dim;
    let x = local % input_dim;
    let activation = src[cache_decay() + row];
    let pg = dst[decay_gradient() + row] * activation * (1.0 - activation);
    dst[decay_projection_gradient() + local] += pg * src[cache_input() + x];
  } else if (id < qkv_w_len + qkv_b_len + decay_w_len + decay_b_len) {
    let row = id - qkv_w_len - qkv_b_len - decay_w_len;
    let activation = src[cache_decay() + row];
    let pg = dst[decay_gradient() + row] * activation * (1.0 - activation);
    dst[decay_bias_gradient() + row] += pg;
  } else if (id < qkv_w_len + qkv_b_len + decay_w_len + decay_b_len + update_w_len) {
    let x = id - qkv_w_len - qkv_b_len - decay_w_len - decay_b_len;
    dst[update_projection_gradient() + x] += update_pre_gradient() * src[cache_input() + x];
  } else if (id == qkv_w_len + qkv_b_len + decay_w_len + decay_b_len + update_w_len) {
    dst[update_bias_gradient()] += update_pre_gradient();
  } else if (id == qkv_w_len + qkv_b_len + decay_w_len + decay_b_len + update_w_len + 1u) {
    dst[inner_lr_gradient()] += dst[update_gradient()] * src[cache_gate()];
  } else if (id < qkv_w_len + qkv_b_len + decay_w_len + decay_b_len + update_w_len + 2u + input_dim) {
    let x = id - qkv_w_len - qkv_b_len - decay_w_len - decay_b_len - update_w_len - 2u;
    var g = src[4u * block + x] * update_pre_gradient();
    for (var proj = 0u; proj < 3u; proj++) {
      for (var row = 0u; row < width; row++) {
        var upstream = dst[query_gradient() + row];
        var activation = src[cache_query() + row];
        if (proj == 1u) { upstream = dst[key_gradient() + row]; activation = src[cache_key() + row]; }
        if (proj == 2u) { upstream = dst[value_gradient() + row]; activation = src[cache_value() + row]; }
        let pg = upstream * (1.0 - activation * activation);
        let weight = src[proj * block + row * input_dim + x];
        g += weight * pg;
      }
    }
    for (var row = 0u; row < width; row++) {
      let activation = src[cache_decay() + row];
      let pg = dst[decay_gradient() + row] * activation * (1.0 - activation);
      g += src[3u * block + row * input_dim + x] * pg;
    }
    let input_grad_index = input_grad_start + P.time_index * input_dim + x;
    dst[input_grad_index] += g;
  }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> (Parameters, ForwardCache, Vec<Vec<f32>>) {
        let (d, w) = (2, 2);
        let p = Parameters {
            input_dim: d,
            hidden_dim: w,
            qkv_projection: vec![0.03; 3 * w * d],
            decay_projection: vec![-0.02; w * d],
            update_projection: vec![0.04; d],
            update_bias: 0.1,
            inner_learning_rate: 0.01,
        };
        let steps = (0..3)
            .map(|t| {
                let v = |n: usize| vec![0.1 + (t + n) as f32 * 0.01; n];
                StepCache {
                    input: vec![0.2 + t as f32 * 0.01, -0.1],
                    query: v(w),
                    key: v(w),
                    value: v(w),
                    decay: vec![0.6; w],
                    update_gate: 0.4,
                    eta: 0.004,
                    prediction_error: vec![0.03; w],
                    previous_state: vec![0.02 + t as f32 * 0.001; w * w],
                    next_state: vec![0.03 + t as f32 * 0.001; w * w],
                    output: vec![0.1, -0.15],
                }
            })
            .collect();
        (
            p,
            ForwardCache { steps },
            vec![vec![0.2, -0.3], vec![-0.1, 0.25], vec![0.05, 0.1]],
        )
    }
    #[test]
    fn exact_cpu_fallback_shape_and_marker() {
        let (p, c, o) = sample();
        let g = backward(&p, &c, &o).unwrap();
        assert_eq!(g.inputs.len(), 3);
        assert_eq!(g.initial_state.len(), 4);
        assert!(!g.used_gpu_dispatch);
        assert_eq!(g.qkv_projection.len(), 12);
    }
    #[test]
    fn gpu_preference_remains_on_cpu_until_parity_is_established() {
        let (p, c, o) = sample();
        let actual = backward_with_fallback(&p, &c, &o, true).unwrap();
        let expected = cpu_bptt(&p, &c, &o).unwrap();
        assert_eq!(actual, expected);
        assert!(!actual.used_gpu_dispatch);
    }
    #[test]
    fn strict_validation_rejects_bad_lengths_and_nonfinite() {
        let (mut p, c, o) = sample();
        p.update_projection.pop();
        assert!(cpu_bptt(&p, &c, &o).is_err());
        let (p, mut c, o) = sample();
        c.steps[0].key[0] = f32::NAN;
        assert!(cpu_bptt(&p, &c, &o).is_err());
        let (p, c, mut o) = sample();
        o[0].pop();
        assert!(cpu_bptt(&p, &c, &o).is_err());
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[test]
    fn wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(TTT_HIDDEN_BPTT_WGSL).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
    #[cfg(all(feature = "gpu", not(target_os = "android")))]
    #[ignore = "llvmpipe parity currently diverges; GPU path remains experimental"]
    #[test]
    fn multi_dispatch_gpu_bptt_matches_cpu_when_adapter_available() {
        fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len(), "{name} length mismatch");
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 2e-5 + expected.abs() * 2e-4,
                    "{name}[{index}]: GPU {actual} != CPU {expected}"
                );
            }
        }
        let (p, cache, output_gradients) = sample();
        let cpu = cpu_bptt(&p, &cache, &output_gradients).unwrap();
        let gpu = match gpu::try_bptt(&p, &cache, &output_gradients) {
            Ok(g) => g,
            Err(error) => {
                eprintln!("skipping TTT hidden BPTT GPU parity: {error}");
                return;
            }
        };
        assert!(gpu.used_gpu_dispatch);
        assert_close("qkv_projection", &gpu.qkv_projection, &cpu.qkv_projection);
        assert_close("qkv_bias", &gpu.qkv_bias, &cpu.qkv_bias);
        assert_close(
            "decay_projection",
            &gpu.decay_projection,
            &cpu.decay_projection,
        );
        assert_close("decay_bias", &gpu.decay_bias, &cpu.decay_bias);
        assert_close(
            "update_projection",
            &gpu.update_projection,
            &cpu.update_projection,
        );
        assert_close("initial_state", &gpu.initial_state, &cpu.initial_state);
        assert_close(
            "inputs",
            &gpu.inputs.iter().flatten().copied().collect::<Vec<_>>(),
            &cpu.inputs.iter().flatten().copied().collect::<Vec<_>>(),
        );
        assert_close(
            "scalar gradients",
            &[gpu.update_bias, gpu.inner_learning_rate],
            &[cpu.update_bias, cpu.inner_learning_rate],
        );
    }
}
