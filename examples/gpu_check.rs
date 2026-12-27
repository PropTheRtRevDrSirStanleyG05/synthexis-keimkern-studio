//! Headless GPU verification: adapter probe, CPU reference + gradient
//! check, GPU-vs-CPU forward/backward comparison when an adapter exists,
//! VRAM budget at scaled config. GUI self-test button runs the same code;
//! this is for verification on Stanley's RTX 3070 without clicking.
//! Run: cargo run --release --example gpu_check
use keimkern_studio::gpu;

fn main() {
    let report = gpu::self_test();
    println!("{}", report.summary());
    if report.gpu.available {
        let f = report.gpu_forward_max_err.unwrap_or(f32::INFINITY);
        let b = report.gpu_backward_max_err.unwrap_or(f32::INFINITY);
        println!("GPU proof: forward max err {f:.2e} (tol 1e-3), backward max err {b:.2e} (tol 1e-2)");
        assert!(f < 1e-3 && b < 1e-2, "GPU/CPU mismatch");
        println!("GPU VERIFIED on {}", report.gpu.name);
    } else {
        println!("No GPU adapter here — CPU fallback verified; run on RTX 3070 host for GPU proof.");
    }
}
