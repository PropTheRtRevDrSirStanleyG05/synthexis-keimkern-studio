use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=TARGET");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_GGUF_LLAMA_CPU");

    let target = env::var("TARGET").unwrap_or_default();
    let llama_cpu_enabled = env::var_os("CARGO_FEATURE_GGUF_LLAMA_CPU").is_some();
    if target != "x86_64-pc-windows-gnu" || !llama_cpu_enabled {
        return;
    }

    // llama-cpp-sys-2 0.1.161 scans for `lib*.a`, but bundled GGML's
    // WIN32 CMake configuration removes the static-library `lib` prefix.
    // Consequently the MinGW build produces ggml*.a archives that the
    // dependency does not add to the final link. Append exact archive names
    // after the Rust libraries and group their transitive dependencies.
    // CXXSTDLIB_STATIC in .cargo/config.toml prevents cc-rs from selecting the
    // DLL import archive; repeat the static archive here after GGML so its
    // std::filesystem references are resolved in archive order.
    println!("cargo:rustc-link-arg=-Wl,--start-group");
    println!("cargo:rustc-link-arg=-Wl,-l:ggml.a");
    println!("cargo:rustc-link-arg=-Wl,-l:ggml-cpu.a");
    println!("cargo:rustc-link-arg=-Wl,-l:ggml-base.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libstdc++.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libgcc_eh.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libgcc.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libmingwex.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libmsvcrt.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libkernel32.a");
    println!("cargo:rustc-link-arg=-Wl,-l:libadvapi32.a");
    println!("cargo:rustc-link-arg=-Wl,--end-group");
}
