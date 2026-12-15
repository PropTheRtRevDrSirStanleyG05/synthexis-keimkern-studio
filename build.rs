//! Adds the upstream ggml archives to Windows GNU final links.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=TARGET");
    println!("cargo:rerun-if-env-changed=DEP_LLAMA_GGML_CMAKE_DIR");

    if env::var("TARGET").as_deref() != Ok("x86_64-pc-windows-gnu")
        || env::var_os("CARGO_FEATURE_GGUF_LLAMA_CPU").is_none()
    {
        return;
    }

    // llama-cpp-sys-2 builds ggml archives without the `lib` prefix and does not
    // emit their link directives for this target. The direct optional dependency
    // exposes its `links` metadata here, so these archives can be linked after
    // the llama archives in the root library/executable's final link step.
    let cmake_dir = env::var_os("DEP_LLAMA_GGML_CMAKE_DIR")
        .map(PathBuf::from)
        .expect("llama-cpp-sys-2 did not expose DEP_LLAMA_GGML_CMAKE_DIR");
    let lib_dir = cmake_dir
        .parent()
        .expect("ggml CMake directory has no parent lib directory");
    let archives = ["ggml.a", "ggml-base.a", "ggml-cpu.a"]
        .into_iter()
        .map(|name| {
            let path = lib_dir.join(name);
            assert!(
                path.is_file(),
                "expected Windows GNU ggml archive is missing: {}",
                path.display()
            );
            path
        })
        .collect::<Vec<_>>();

    println!("cargo:rustc-link-arg=-Wl,--start-group");
    for archive in archives {
        println!("cargo:rustc-link-arg={}", archive.display());
    }
    println!("cargo:rustc-link-arg=-Wl,--end-group");

    // Cargo's dependency link-lib directives can precede these manually-added
    // archives. Repeat the MinGW runtimes after the archives so their C/C++,
    // math, CRT, Win32, and registry imports resolve in the final link order.
    // Request static runtimes when supported; the GNU GCC driver used for this
    // cross-build can still emit DLL imports, so the Windows ZIP carries them.
    println!("cargo:rustc-link-arg=-static-libstdc++");
    println!("cargo:rustc-link-arg=-static-libgcc");
    for library in ["stdc++", "m", "mingwex", "msvcrt", "kernel32", "advapi32"] {
        println!("cargo:rustc-link-arg=-l{library}");
    }
}
