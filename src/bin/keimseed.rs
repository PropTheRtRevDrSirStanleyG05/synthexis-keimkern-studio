//! keimseed CLI: seedify / verify / export / info for .keimseed v2 files.
use seedcore_lab::gpu::DeviceChoice;
use seedcore_lab::gpu_seedify::seedify_file_device;
use seedcore_lab::native_seed::{open_native_seed, seed_native_gguf, verify_native_seed};
use seedcore_lab::seedify::*;
use seedcore_lab::seedify_frontier::{
    flagship_decode, flagship_encode, FlagshipTensor, LibraryTier,
};
use std::process::exit;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}
fn report_json(r: &SeedifyReport2, extra: serde_json::Value) -> String {
    let mut v = serde_json::json!({
        "source_bytes": r.source_bytes, "checkpoint_bytes": r.checkpoint_bytes,
        "weights": r.weights, "bits_per_weight": r.bits_per_weight,
        "mse": r.mse, "cosine": r.cosine,
        "nonfinite_sanitized": r.nonfinite_sanitized, "seconds": r.seconds,
        "weights_per_sec": r.weights as f64 / r.seconds.max(1e-9),
        "peak_rss_kib": peak_rss_kib(),
        "per_tensor": r.per_tensor.iter().map(|t| serde_json::json!({
            "name": t.name, "numel": t.numel, "mse": t.mse, "cosine": t.cosine, "raw": t.raw
        })).collect::<Vec<_>>(),
    });
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, val) in e {
            o.insert(k.clone(), val.clone());
        }
    }
    v.to_string()
}
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let run = |r: Result<String, String>| match r {
        Ok(s) => println!("{s}"),
        Err(e) => {
            eprintln!("keimseed error: {e}");
            exit(1);
        }
    };
    match cmd {
        "seedify" => {
            let input = arg(&args, "--input").unwrap_or_else(|| {
                eprintln!("--input required");
                exit(2)
            });
            let out = arg(&args, "--out").unwrap_or_else(|| "seedified.keimseed".into());
            // FLAGSHIP DEFAULT (Stanley 2026-12-12): --preset flagship
            // = entropy-4bit + G128 container (.keimf4g). Archive bulk
            // stays seed 3bpw v2; native stays native bpw (native-seed).
            if matches!(
                arg(&args, "--preset").as_deref(),
                Some("flagship") | Some("entropy4-g128")
            ) {
                // Streaming per-tensor encode (flagship sources are tens of
                // GB; parse_model_file would need >100GB RAM at f32).
                // --mlp-only strips attention/multimodal like archive tier.
                let mlp_only = args.iter().any(|a| a == "--mlp-only");
                run((|| -> Result<String, String> {
                    use std::io::Write;
                    let mut src = open_model(&input)?;
                    if mlp_only {
                        src.tensors.retain(|t| is_mlp_tensor(&t.name));
                        if src.tensors.is_empty() {
                            return Err("flagship: --mlp-only kept no tensors".into());
                        }
                    }
                    let tmp_out = format!("{out}.tmp");
                    let mut w = std::io::BufWriter::new(
                        std::fs::File::create(&tmp_out)
                            .map_err(|e| format!("create {tmp_out}: {e}"))?,
                    );
                    w.write_all(b"KEIMF4G1").map_err(|e| e.to_string())?;
                    w.write_all(&(src.tensors.len() as u32).to_le_bytes())
                        .map_err(|e| e.to_string())?;
                    let (mut weights, mut file_bytes, mut raw_tensors) = (0usize, 12usize, 0usize);
                    let (mut dot, mut na, mut nb, mut se) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for t in &src.tensors {
                        let mut data: Vec<f32> = Vec::with_capacity(t.numel());
                        stream_tensor(&src, t, 1 << 20, |vals| {
                            data.extend_from_slice(vals);
                            Ok(())
                        })?;
                        let ft = FlagshipTensor {
                            name: t.name.clone(),
                            shape: t.shape.clone(),
                            data,
                        };
                        let (blob, rep) = flagship_encode(std::slice::from_ref(&ft));
                        // Strip 12-byte container header; record follows.
                        w.write_all(&blob[12..]).map_err(|e| e.to_string())?;
                        weights += rep.weights;
                        file_bytes += blob.len() - 12;
                        raw_tensors += rep.raw_tensors;
                        // Reconstruct aggregate cosine/mse from per-tensor
                        // report is lossy; recompute via decode of record.
                        let dec = flagship_decode(&blob)?;
                        for (a, b) in ft.data.iter().zip(&dec[0].data) {
                            dot += *a as f64 * *b as f64;
                            na += (*a as f64).powi(2);
                            nb += (*b as f64).powi(2);
                            se += (*a as f64 - *b as f64).powi(2);
                        }
                    }
                    w.flush().map_err(|e| e.to_string())?;
                    drop(w);
                    std::fs::rename(&tmp_out, &out)
                        .map_err(|e| format!("rename {tmp_out} -> {out}: {e}"))?;
                    Ok(serde_json::json!({
                        "input": input, "output": out, "tier": LibraryTier::Flagship.preset_name(),
                        "mlp_only": mlp_only, "tensors": src.tensors.len(),
                        "weights": weights, "checkpoint_bytes": file_bytes,
                        "effective_bpw": file_bytes as f64 * 8.0 / weights.max(1) as f64,
                        "cosine": if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 },
                        "mse": if weights > 0 { se / weights as f64 } else { 0.0 },
                        "raw_tensors": raw_tensors,
                        "license_note": "derivative of source weights; source license travels",
                    }).to_string())
                })());
                return;
            }
            let bpw: f64 = arg(&args, "--bpw")
                .and_then(|s| s.parse().ok())
                .unwrap_or(3.0);
            if bpw < 3.0 {
                eprintln!("seedify refused: {bpw} bpw below 3bpw minimum for non-native models (Stanley rule); native binary/ternary: keimseed native-seed");
                exit(2);
            }
            let mut cfg = if bpw <= 1.5 {
                SeedifyConfig2::compact_1bpw()
            } else if bpw >= 4.5 {
                SeedifyConfig2::quality_6bpw()
            } else if arg(&args, "--preset").as_deref() == Some("v2") {
                SeedifyConfig2::quality_3bpw_v2()
            } else {
                SeedifyConfig2::quality_3bpw()
            };
            if let Some(t) = arg(&args, "--threads").and_then(|s| s.parse().ok()) {
                cfg.threads = t;
            }
            if let Some(c) = arg(&args, "--candidates").and_then(|s| s.parse().ok()) {
                cfg.candidates = c;
            }
            let choice = match arg(&args, "--gpu")
                .or_else(|| arg(&args, "--device"))
                .unwrap_or_else(|| "auto".into())
                .as_str()
            {
                "cpu" => DeviceChoice::Cpu,
                "gpu" => DeviceChoice::Gpu,
                "auto" => DeviceChoice::Auto,
                other => {
                    eprintln!("--gpu must be auto|cpu|gpu, got {other}");
                    exit(2);
                }
            };
            if args.iter().any(|a| a == "--mlp-only") {
                // MLP/expert-only stripped seedify (CPU batched-SIMD path).
                run(seedify_file_mlp_only(&input, &out, &cfg).map(|r| {
                    report_json(
                        &r,
                        serde_json::json!({
                            "input": input, "output": out, "nominal_bpw": cfg.nominal_bpw(),
                            "mlp_only": true, "device_used": "cpu",
                            "license_note": "derivative of source weights; source license travels",
                        }),
                    )
                }));
                return;
            }
            run(
                seedify_file_device(&input, &out, &cfg, choice).map(|(r, info)| {
                    report_json(
                        &r,
                        serde_json::json!({
                            "input": input, "output": out, "nominal_bpw": cfg.nominal_bpw(),
                            "device_used": info.used, "device": info.device.summary(),
                            "vram_bytes": info.vram_bytes, "device_note": info.note,
                            "license_note": "derivative of source weights; source license travels",
                        }),
                    )
                }),
            );
        }
        "export-source" => {
            // Dequantize GGUF (incl. Q4_K/Q6_K lower quants) / safetensors
            // source to F32 safetensors: exactly what seedify sees.
            let input = arg(&args, "--input").unwrap_or_else(|| {
                eprintln!("--input required");
                exit(2)
            });
            let out = arg(&args, "--out").unwrap_or_else(|| "dequantized.safetensors".into());
            run(export_source_safetensors(&input, &out)
                .map(|_| serde_json::json!({"input": input, "output": out}).to_string()));
        }
        "verify" => {
            let source = arg(&args, "--source").unwrap_or_else(|| {
                eprintln!("--source required");
                exit(2)
            });
            let seed = arg(&args, "--seed").unwrap_or_else(|| {
                eprintln!("--seed required");
                exit(2)
            });
            run(verify_seed_file(&source, &seed)
                .map(|r| report_json(&r, serde_json::json!({"source": source, "seed": seed}))));
        }
        "export" => {
            let seed = arg(&args, "--seed").unwrap_or_else(|| {
                eprintln!("--seed required");
                exit(2)
            });
            let out = arg(&args, "--out").unwrap_or_else(|| "reconstructed.safetensors".into());
            if seed.ends_with(".keimf4g") {
                run(std::fs::read(&seed)
                    .map_err(|e| e.to_string())
                    .and_then(|b| flagship_decode(&b))
                    .and_then(|ts| {
                        let tensors: Vec<Tensor> = ts
                            .into_iter()
                            .map(|t| Tensor {
                                name: t.name,
                                shape: t.shape,
                                data: t.data,
                            })
                            .collect();
                        std::fs::write(&out, write_safetensors(&tensors)).map_err(|e| e.to_string())
                    })
                    .map(|_| {
                        serde_json::json!({"seed": seed, "output": out,
                        "tier": LibraryTier::Flagship.preset_name()})
                        .to_string()
                    }));
                return;
            }
            run(export_safetensors(&seed, &out)
                .map(|_| serde_json::json!({"seed": seed, "output": out}).to_string()));
        }
        "info" => {
            let input = arg(&args, "--input").unwrap_or_else(|| {
                eprintln!("--input required");
                exit(2)
            });
            if input.ends_with(".keimnsd") {
                run(open_native_seed(&input).map(|s| {
                    serde_json::json!({
                        "path": input, "file_bytes": s.file_bytes,
                        "weights": s.tensors.iter().map(|t| t.numel()).sum::<usize>(),
                        "tensors": s.tensors.iter().map(|t| serde_json::json!({
                            "name": t.name, "shape": t.shape, "gguf_ty": t.gguf_ty,
                            "transform": t.transform, "byte_len": t.byte_len
                        })).collect::<Vec<_>>(),
                    })
                    .to_string()
                }));
            } else if input.ends_with(".keimf4g") {
                run(std::fs::read(&input).map_err(|e| e.to_string())
                    .and_then(|b| flagship_decode(&b).map(|ts| (b.len(), ts)))
                    .map(|(bytes, ts)| serde_json::json!({
                        "path": input, "file_bytes": bytes,
                        "tier": LibraryTier::Flagship.preset_name(),
                        "weights": ts.iter().map(|t| t.data.len()).sum::<usize>(),
                        "effective_bpw": bytes as f64 * 8.0 / ts.iter().map(|t| t.data.len()).sum::<usize>().max(1) as f64,
                        "tensors": ts.iter().map(|t| serde_json::json!({
                            "name": t.name, "shape": t.shape })).collect::<Vec<_>>(),
                    }).to_string()));
            } else if input.ends_with(".keimseed") {
                run(open_seed_file(&input).map(|s| {
                    serde_json::json!({
                        "path": input, "file_bytes": s.file_bytes,
                        "cfg": {"block": s.cfg.block, "basis_k": s.cfg.basis_k,
                                "candidates": s.cfg.candidates, "coeff_bits": s.cfg.coeff_bits},
                        "tensors": s.tensors.iter().map(|t| serde_json::json!({
                            "name": t.name, "shape": t.shape, "raw": t.raw, "byte_len": t.byte_len
                        })).collect::<Vec<_>>(),
                    })
                    .to_string()
                }));
            } else {
                run(open_model(&input).map(|m| {
                    serde_json::json!({
                        "path": input, "format": m.format, "file_bytes": m.file_bytes,
                        "metadata": m.metadata,
                        "weights": m.tensors.iter().map(|t| t.numel()).sum::<usize>(),
                        "tensors": m.tensors.iter().map(|t| serde_json::json!({
                            "name": t.name, "shape": t.shape, "dtype": t.dtype.name()
                        })).collect::<Vec<_>>(),
                    })
                    .to_string()
                }));
            }
        }
        "native-seed" => {
            let input = arg(&args, "--input").unwrap_or_else(|| {
                eprintln!("--input required");
                exit(2)
            });
            let out = arg(&args, "--out").unwrap_or_else(|| "native.keimnsd".into());
            run(seed_native_gguf(&input, &out).map(|r| {
                serde_json::json!({
                    "input": input, "output": out, "arch": r.arch,
                    "source_bytes": r.source_bytes, "seeded_bytes": r.seeded_bytes,
                    "weights": r.weights, "source_bpw": r.source_bpw,
                    "seeded_bpw": r.seeded_bpw, "native_weights": r.native_weights,
                    "native_seeded_bytes": r.native_seeded_bytes, "native_bpw": r.native_bpw,
                    "tensors": r.tensors, "hadamard_tensors": r.hadamard_tensors,
                    "seconds": r.seconds, "peak_rss_kib": peak_rss_kib(),
                    "lossless": true,
                    "license_note": "derivative of source weights; source license travels",
                })
                .to_string()
            }));
        }
        "verify-native" => {
            let source = arg(&args, "--source").unwrap_or_else(|| {
                eprintln!("--source required");
                exit(2)
            });
            let seed = arg(&args, "--seed").unwrap_or_else(|| {
                eprintln!("--seed required");
                exit(2)
            });
            run(verify_native_seed(&source, &seed).map(|r| {
                serde_json::json!({
                    "source": source, "seed": seed, "arch": r.arch, "bit_exact": true,
                    "source_bytes": r.source_bytes, "seeded_bytes": r.seeded_bytes,
                    "weights": r.weights, "source_bpw": r.source_bpw,
                    "seeded_bpw": r.seeded_bpw, "native_bpw": r.native_bpw,
                    "tensors": r.tensors, "hadamard_tensors": r.hadamard_tensors,
                    "seconds": r.seconds,
                })
                .to_string()
            }));
        }
        _ => {
            eprintln!("usage: keimseed seedify|verify|export|export-source|info|native-seed|verify-native --input/--source/--seed ...");
            exit(2);
        }
    }
}
