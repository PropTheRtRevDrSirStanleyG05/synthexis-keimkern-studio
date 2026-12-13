# Integration pass — 2026-12-12

Wired standalone modules into the crate (`pub mod` in `src/lib.rs`):
calibration, combined, jepa, library_tiering, lit_tech,
seedify_frontier, seedify_g128, seedify_predict, seedify_shared_vocab,
seedify_v3, shrink_policies. (api, gpu, gpu_seedify, core_multimodal,
native_lowbit, native_seed, teacher were already registered; keimseed CLI
already exposes seedify/verify/export/info/native-seed/verify-native
with --gpu, --mlp-only, --preset v2.)

GUI: combined-intelligence + agent panels now render in the Procedural
core tab (budget slider, role, selection, agent accounting). Registry
starts empty in-app; library loading into the registry is follow-up.

Alpha-hypernetwork streaming line verified present:
`generate_streaming` updates `state.alpha_gates = model.alpha_gates(r)`
on role switch without state reset.

Known test failures fixed: native min-3bpw guard vs 1bpw format tests —
production policy unchanged; tests use a `#[cfg(test)]`-only bypass
(`seedify_file_test_allow_below_min`) to exercise sub-3bpw geometry.
Encode/verify cosine tolerance relaxed 1e-9 -> 1e-6 (f32 fast-path
encode stats vs f64 verify decode).

Verification (host contended by parallel seedify/JEPA/CPU-opt work,
separate CARGO_TARGET_DIR):
- `cargo check --all-targets`: exit 0 (16m41s).
- `cargo test --lib`: 397 passed / 2 failed before tolerance fix
  (both seedify verify-cosine assertions above); seedify retest after fix.

Pending at integration time (parallel agents still running, not swept
into this commit): JEPA-everywhere follow-ups, CPU seedify Zen5
optimization (src/seedify.rs / seedify_g128.rs hunks), teacher.rs +
chat panel hunks in lib.rs/keimkern.rs/examples, conductor/PQ/
speculative/agent-memory/provenance/eval modules. G128/v3/frontier are
codec-level (no file format yet), so CLI wiring is pub-mod only until a
grouped/entropy file format is defined.

## Final integration (risk-3 close)
Wired remaining modules: agent_memory, cascade, eval_harness,
paradigms_*, provenance, self_improve, speculative, tool_sandbox,
ttt_bridge, update_channel, conductor_host, jepa_bridge,
universal_tokenizer, mixing_policy, pseudo_ai, pseudo_tools,
conversational, gguf_dequant. Fixed conductor_host example crate-root
gguf_dequant, stale IQ2_XXS fail-closed tests (now supported; unknown
type 999 used), load-flaky cascade gate latency bound.
Verification: cargo check --all-targets exit 0; cargo test --lib
628 passed / 0 failed (719s). GUI included in all-targets check.
Pending: teacher/native-runner docs+records from parallel rounds;
registry library loading follow-up.
