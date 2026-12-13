//! Pseudo-AI IR-round bench: FM-index, Random Indexing,
//! e-graph, CEGIS, ATN, AIML, CBR, experience cache, compact
//! IR, Gate1/2/3. Run:
//! rustc -O --edition 2021 examples/pseudo_ir_bench.rs -o /tmp/pirb && /tmp/pirb
#[path = "../src/pseudo_ir.rs"]
mod pseudo_ir;
use pseudo_ir::*;
use std::collections::HashMap;
use std::time::Instant;

fn main() {
    let t0 = Instant::now();
    // FM-index over a repeated corpus.
    let corpus = "the seeded expert generates weights on demand and discards them; \
        pseudo tiers answer first; the conductor mixes only when needed. ".repeat(200);
    let idx = FmIndex::build(corpus.as_bytes());
    let view = idx.view();
    let count = view.count(b"seeded expert");
    let locs = view.locate(b"conductor", 4);
    println!("FM-index: corpus {} B, index {} B, count(seeded expert)={}, locate(conductor)={:?}",
        corpus.len(), idx.resident_bytes(), count, locs);
    assert_eq!(count, 200);

    // Random Indexing semantics.
    let mut ri = RandomIndexing::new(512);
    for _ in 0..8 {
        ri.train("the cat sat on the mat and the dog sat on the rug", 2);
        ri.train("cats and dogs are common pets at home", 2);
        ri.train("quantum physics studies particles and waves", 2);
    }
    println!("RandomIndexing: sim(cat,dog)={:.3} sim(cat,quantum)={:.3} nearest(cat)={:?} resident={} B",
        ri.similarity("cat", "dog").unwrap(),
        ri.similarity("cat", "quantum").unwrap_or(0.0),
        ri.nearest("cat", 3), ri.resident_bytes());

    // E-graph simplification.
    for e in ["x * 1 + 0", "(x + 2) + 3", "2 * 3 + x * 0", "x + x"] {
        let (best, class) = simplify_expr(e).unwrap();
        println!("e-graph: {} -> {} (class {})", e, best, class);
    }

    // CEGIS with oracle counterexamples.
    let sketch = parse_ir("x * ? + ?").unwrap();
    let env = |x: i64| -> HashMap<String, i64> {
        [("x".to_string(), x)].into_iter().collect() };
    let oracle = |e: &HashMap<String, i64>| Some(3 * e["x"] + 2);
    let r = cegis(&sketch, &[(env(0), 2)], Some(&oracle), &["x"]).unwrap();
    println!("CEGIS: {} after {} iterations, {} counterexamples",
        r.expr, r.iterations, r.counterexamples);

    // ATN / AIML / CBR / experience.
    let atn = Atn::builtin();
    println!("ATN: {}", atn.parse("remind me to call mom tomorrow").unwrap());
    let aiml = AimlEngine::with_builtins();
    println!("AIML: {}", aiml.respond("my name is Stanley", None).unwrap());
    let mut cb = CaseBase::new();
    cb.retain(Case {
        problem: [("lang".into(), "rust".into()),
                  ("error".into(), "borrow".into())].into_iter().collect(),
        solution: "clone the {thing} or restructure borrows".into(),
        outcome: 0.9 });
    let problem: HashMap<String, String> =
        [("lang".into(), "rust".into()), ("error".into(), "borrow".into()),
         ("thing".into(), "vector".into())].into_iter().collect();
    println!("CBR: {:?}", cb.solve(&problem).unwrap());
    let mut cache = ExperienceCache::new();
    cache.retain_verified("sort a list", "sort(xs)", true);
    println!("Experience: {:?}", cache.lookup("sort a list").unwrap());

    // Compact IR + fallback packet + gates.
    let e = parse_ir("add(x * 3, 42)").unwrap();
    let mut bytes = Vec::new();
    encode_ir(&e, &mut bytes);
    let packet = fallback_packet(&e, 0.42);
    println!("Compact IR: {} B vs text {} B; fallback packet {} B roundtrip={}",
        bytes.len(), e.to_string().len(), packet.len(),
        parse_fallback_packet(&packet).unwrap().0 == e);
    for s in [
        GateSignals { exact_conf: 1.0, pseudo_conf: 0.0, coverage: 0.0,
            novelty: 0.0, verifier: 0.0 },
        GateSignals { exact_conf: 0.0, pseudo_conf: 0.95, coverage: 1.0,
            novelty: 0.1, verifier: 1.0 },
        GateSignals { exact_conf: 0.0, pseudo_conf: 0.4, coverage: 0.3,
            novelty: 0.9, verifier: 0.0 },
    ] {
        let d = gate_decide(&s);
        println!("Gate: {:?} score {:.2} serve {}", d.gate, d.score, d.serve);
    }
    println!("total bench wall: {:?}", t0.elapsed());
}
