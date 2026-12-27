use std::path::Path;
use std::time::Instant;
use keimkern_studio::lowram_coding::*;

fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let root = Path::new(&root);
    let rss0 = rss_bytes();
    let t0 = Instant::now();
    let mut coder = LowRamCoder::new(root).expect("index");
    let build_ms = t0.elapsed().as_millis();
    println!("files={} source_MB={:.2} index_resident_MB={:.2} build_ms={} rss_delta_MB={:.2}",
        coder.index.files.len(),
        coder.index.total_source_bytes as f64 / 1e6,
        coder.index.resident_bytes() as f64 / 1e6, build_ms,
        (rss_bytes() as f64 - rss0 as f64) / 1e6);
    let saved = coder.index.save(Path::new("/tmp/keim-lowram-index.txt")).unwrap_or(0);
    println!("index_disk_MB={:.2} symbols={} trigrams={}",
        saved as f64 / 1e6, coder.index.symbol_def.len(), coder.index.trigram.len());
    let defs: usize = coder.index.files.iter().map(|f| f.defs.len()).sum();
    println!("defs={} parsers={:?}", defs, coder.index.parser_counts());
    // Heuristic vs real parser on the same repo files.
    let (mut heur, mut real, mut heur_only, mut real_only) = (0, 0, 0, 0);
    let t2 = Instant::now();
    for f in &coder.index.files {
        if let Ok(text) = std::fs::read_to_string(root.join(&f.path)) {
            let h: std::collections::HashSet<String> =
                extract_symbols_heuristic(&text, f.lang).into_iter().collect();
            let r: std::collections::HashSet<String> =
                f.symbols.iter().cloned().collect();
            heur += h.len(); real += r.len();
            heur_only += h.difference(&r).count();
            real_only += r.difference(&h).count();
        }
    }
    println!("heuristic_names={} real_names={} heuristic_only={} real_only={} compare_ms={}",
        heur, real, heur_only, real_only, t2.elapsed().as_millis());

    // Task mix: symbol lookups + searches + completions (local) vs open-ended (expert).
    let mut tasks: Vec<String> = coder.index.symbol_def.keys().take(20)
        .map(|s| format!("where is {s}")).collect();
    for q in ["universal 3D modeling", "Chimera", "fn main", "struct", "impl"] {
        tasks.push(format!("search {q}"));
    }
    for p in ["complete: pub fn", "complete: let mut", "complete: impl"] {
        tasks.push(p.into());
    }
    for q in ["write a distributed consensus protocol",
              "design a new recurrent architecture",
              "explain quantum error correction"] {
        tasks.push(q.into());
    }
    let t1 = Instant::now();
    for task in &tasks {
        let a = coder.answer(task);
        println!("[{}] conf={:.2} {}us {}", a.tier.name(), a.confidence,
            a.latency_us, task.chars().take(50).collect::<String>());
    }
    println!("tasks={} resolved_without_experts={:.1}% total_ms={} resident_MB={:.2} rss_MB={:.2}",
        coder.total, coder.resolved_without_experts_pct(),
        t1.elapsed().as_millis(), coder.resident_bytes() as f64 / 1e6,
        rss_bytes() as f64 / 1e6);

    let diff = "diff --git a/src/lib.rs b/src/lib.rs\n+++ b/src/lib.rs\n+pub mod lowram_coding;\n";
    let dc = diff_context(&coder.index, diff, 8192);
    println!("diff_context_bytes={} changed={:?}", dc.bytes, dc.changed_files);
    let sel = affected_tests(&coder.index, &dc.changed_files);
    println!("affected_tests={} cmd={}", sel.tests.len(), sel.command);
    let bc = build_cache(root);
    println!("build_cache target_MB={:.1} incremental={} sccache={} advice={}",
        bc.target_bytes as f64 / 1e6, bc.incremental, bc.sccache, bc.advice);
    println!("lsp_rust_analyzer={}", lsp_available());
}
