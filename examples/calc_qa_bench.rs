//! Numeric-QA before/after calculator grounding (measured).
//! Same questions through PseudoEngine + CfC/DEQ finalize with the
//! grounding gate OFF vs ON. Accuracy: expected numeral present.
//! Hallucinated-numeral: a bare numeric answer that is wrong.
use keimkern_studio::pseudo_ai::PseudoEngine;
use keimkern_studio::pseudo_brain::CentralExecutive;

fn main() {
    let qa: &[(&str, f64)] = &[
        ("what is 17 * 24?", 408.0),
        ("what is 123 + 456?", 579.0),
        ("what is 1000 / 8?", 125.0),
        ("what is 15% of 240?", 36.0),
        ("what is 2^10?", 1024.0),
        ("what is sqrt(144)?", 12.0),
        ("what is 7! ?", 5040.0),
        ("convert 5 km to miles", 3.10686),
        ("convert 100 celsius to fahrenheit", 212.0),
        ("what is twenty three plus nineteen?", 42.0),
        ("what is 0.1 + 0.2?", 0.3),
        ("what is 1/3 + 1/6?", 0.5),
        ("what is 99 * 99?", 9801.0),
        ("what is 45 squared?", 2025.0),
        ("what is 18% of 50?", 9.0),
        ("how many minutes in 3 hours?", 180.0),
        ("what is 256 / 16?", 16.0),
        ("what is 13 * 13?", 169.0),
        ("what is 500 - 137?", 363.0),
        ("what is 6 cubed?", 216.0),
        ("convert 2 hours to minutes", 120.0),
        ("what is 75% of 80?", 60.0),
        ("what is 11 * 12?", 132.0),
        ("what is 1000000 / 1000?", 1000.0),
        ("what is 3.5 * 4?", 14.0),
        ("what is 81 / 9?", 9.0),
        ("what is 2 + 3 * 4?", 14.0),
        ("what is (2 + 3) * 4?", 20.0),
        ("what is 10% of 10% of 1000?", 10.0),
        ("convert 1 mile to km", 1.609344),
    ];
    for grounding in [false, true] {
        let engine = PseudoEngine::with_builtins();
        let mut brain = CentralExecutive::new();
        brain.calculator_grounding = grounding;
        let (mut correct, mut hallucinated, mut answered) = (0, 0, 0);
        for (q, expected) in qa {
            let raw = engine
                .answer(q)
                .map(|a| (a.text, a.mechanism, a.confidence))
                .unwrap_or_else(|| ("I don't know.".into(), "none", 0.1));
            let fin = brain.finalize_answer(q, &raw.0, raw.1, raw.2);
            let nums = keimkern_studio::calc_grounding::numerals_in(&fin.text);
            let vals: Vec<f64> = nums
                .iter()
                .filter_map(|n| n.trim_end_matches('%').replace(',', "").parse().ok())
                .collect();
            if !vals.is_empty() {
                answered += 1;
            }
            let hit = vals
                .iter()
                .any(|v| (v - expected).abs() <= 1e-4 * expected.abs().max(1.0));
            if hit {
                correct += 1;
            } else if !vals.is_empty() {
                hallucinated += 1;
                println!(
                    "grounding={grounding} MISS {q} expected={expected} got={:?}",
                    fin.text
                );
            } else {
                println!("grounding={grounding} NO-NUMERAL {q} got={:?}", fin.text);
            }
        }
        println!(
            "grounding={} total={} answered={} correct={} accuracy={:.1}% hallucinated_numeral_answers={} rate={:.1}%",
            grounding,
            qa.len(),
            answered,
            correct,
            100.0 * correct as f64 / qa.len() as f64,
            hallucinated,
            100.0 * hallucinated as f64 / qa.len() as f64
        );
    }
    // Deliberately wrong drafts through the gate (anti-hallucination).
    let mut brain = CentralExecutive::new();
    let cases = [
        ("what is 17 * 24?", "400"),
        ("what is 15% of 240?", "35"),
        ("compute 99*99", "99 * 99 = 9701"),
        ("what is 5 / 0?", "5"),
    ];
    for (q, draft) in cases {
        let fin = brain.finalize_answer(q, draft, "test", 0.9);
        println!(
            "wrong-draft {q} draft={draft:?} -> {:?} [{}]",
            fin.text,
            fin.grounding.status_line()
        );
    }
}
