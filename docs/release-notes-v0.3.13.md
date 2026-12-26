# Synthexis KeimKern Studio v0.3.13

Bug hunt, code verification, remainders, and ten architecture additions on top of v0.3.12. Full test suite: **1,766 passed / 0 failed / 2 ignored** (effective; the full run caught one router bug — explicit 9B preset reduced on prior alone — fixed so preset reduction requires verified history).

## Bug hunt — critical/high fixes

- Escalation loopback-prefix bypass (`127.0.0.1.evil.com` could exfiltrate prompt/BYOK key): proper host parsing, redirects disabled, bounded reads.
- GUI escalation silently substituting Pollinations for the configured BYOK provider.
- Repo-agent verification bypassable by editing test files, empty candidate on a green repo, vacuous allowlist, argv0 basename rewrite.
- Sandbox grandchild pipe-hang, forgeable fixed sentinel, output deadlock.
- Weight-editor NaN gate bypass, dishonest empty-canary label, rejected delta exported.
- Calculator gate corrupting correct fraction/scientific claims, failing open on prose, inventing date/range traces taught to Titans.
- Titans/RMA NaN poisoning breaking their own serialization.
- Session validation panicking instead of failing closed.
- Reasoning-core out-of-bounds read, OOM configs, NaN scale.
- Knowledge ingest symlink escape/cycle and whole-file-read OOM; longdoc sidecar huge allocation from a tiny header.
- Benchmark attribution: Core/Expert tiers bypassed `finalize_answer` (now get calculator gate + attribution); harness dropped brain/confidence and never set preset env — fixed. Off preset runs exactly 1 reasoning pass.

## Code verification by language

12 mechanisms — static/lint, type/shape inference, generated unit tests, property-based testing with shrinking, bounded seeded fuzzing, differential testing, mutation kill-rate, contracts, bounded symbolic solving, taint/security scan, complexity profiling, coverage + canary + deterministic replay — plus dependency/license audit across 8 manifest formats, over 18 language adapters: JavaScript, TypeScript, Python, Rust, C, C++, Java, Kotlin, C#, Go, PHP, Ruby, Swift, Lua, SQL, HTML/CSS, shell, WebAssembly text.

Measured: **18/18 seeded bugs caught, 0/18 clean false positives**; mutation kill rate 1.0 good tests vs 0.0 weak; complexity exponent 1.18 linear vs 2.14 quadratic. JavaScript/TypeScript/Python execute sandboxed; the other 15 languages are static+contract+symbolic only and labeled `static-only:`. `verified-by-execution` only when real tests ran and passed; `UNVERIFIED` fail-closed otherwise. Active internal gate in `finalize_answer` (default on, `KEIMKERN_CODE_VERIFICATION=off` disables), not a callable tool.

## Remainders finished

- **Word-problem calculator perception:** precision-first extractor; every numeral consumed or abstain; date/phone/range/approximation guards; unit consistency; ambiguity abstains. 116 fixtures (83 positive, 33 must-abstain): **precision 1.000, recall 1.000, zero false positives**. The grounding gate now receives verified traces on prose math.
- **Separate-process sandbox harness:** supervisor/evaluator/worker processes; nonce/spec/expected never in candidate-readable files, env, or cmdline; candidate stdout never parsed; `setsid` grandchildren swept; flood hard-kill; 9 adversarial tests. Also fixed pre-existing group-kill argument parsing that killed the wrong process group.
- **CRC formats:** STTN0002, SRMA0002, KEIMST6 with CRC-32 verified before parsing; older formats still load; corruption/truncation/trailing bytes/downgrade-relabel fail closed; migration re-save byte-identical.
- Architecture-additions production wiring completed (router/consolidator/skills in the answer path, hard caps with counted evictions).
- Weight-editor held-out pairs never presented before scoring; delta-norm exact at every rank.
- Knowledge/longdoc resident bounds enforced with counted evictions.
- Seed-era docs given historical banners; README present-tense claims rewritten.

## Ten additions (measured)

1. Failure-driven curriculum — 64 tasks / 8 categories, contaminated clusters rejected, no benchmark contamination.
2. Self-consistency voting — calculator arbitration beats popularity; tie/split abstains.
3. Citation verifier, lexical+semantic hybrid (0.65 semantic + 0.35 lexical, hard entity/numeric/negation/antonym gates win): **precision 1.000, recall 1.000** on 23 fixtures vs lexical-only 0.385/0.500 and semantic-only 0.588/1.000.
4. Golden regression corpus — tamper catch 8/8, gate closes on canary failure.
5. Internal red-team suite — **23/23 blocked** (found and fixed a paraphrase injection evasion).
6. Math proof checker lite — polynomial identities/chains/inequalities, first bad step located.
7. Knowledge-pack provenance/licensing manifest — per-chunk source/license/SHA-256.
8. Local-only diagnostics — 192 B counters, nothing leaves the device.
9. Multilingual perception (es/fr/de/pt) — 24/24 fixtures, wired into calculator perception.
10. Accessibility helpers — keyboard order, focus labels, screen-reader announcements, audit catches 6 issue kinds (GUI widget wiring remains).

## Honest bounds

- Updated public benchmarks are **deferred** — no new benchmark numbers in this release; Dec 23 results (37.38% baseline / 86.12% exact-reference-memory repeat) stand, old results not hidden. Word-problem perception was the prerequisite fix.
- Sandbox is process isolation, not a kernel sandbox; same-user candidate can read same-user files / use network without bubblewrap.
- Static language adapters are tokenizer/shape inference, not compilers; taint is sink-pattern, not dataflow; symbolic solving is bounded-domain.
- Citation similarity + gates is not formal entailment.
- Reasoning/Chimera weights are deterministic-initialized + curriculum/verified-trace trained, not frontier-trained. No frontier/parity claims.
- RTX 3070 GPU validation, real-node clustering, and phone validation still require Stanley's hardware.
