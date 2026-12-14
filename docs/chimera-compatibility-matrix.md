# Chimera compatibility and test matrix

Chimera is the shared, editable recurrence recipe used by Seed AI, Pseudo-AI, and the approved Pseudo-AI + GGUF route. It is not a separate model or checkpoint. A GGUF bridge uses a per-artifact tokenizer/input adapter into that shared recipe; a passing bridge test is specific to the exact GGUF file, quantization, and Chimera checkpoint.

## Deferred next phase

After the canonical model-ID, exact-artifact GGUF bridge, and Seed AI/Pseudo-AI/GGUF recurrence verification gate is complete, the next Pseudo-AI improvement phase should examine routing quality. Routing improvements are deliberately deferred from this bridge pass.

## AI type × model family

This matrix distinguishes the three AI types from the model family. “Verified” applies only to the exact test artifact shown below, not the whole family.

| AI type | Qwen 3.5 family | Gemma 4 family |
|---|---|---|
| Seed AI | **Procedural recurrence/session path tested** in the API, including a Pseudo-AI turn absorbed before a generated turn. This is not a Qwen-weight/tokenizer adapter; no Qwen-family bridge is claimed. | **Procedural recurrence/session path tested** in the API, but it does not implement Gemma weights or tokenizer; no Gemma-family bridge is claimed. |
| Pseudo-AI | **Pseudo turn absorption is covered by API tests; exact combined API smokes passed for Qwen3.5-0.8B Q4_K_M and Gemma 4 E2B Q4_K_M.** Pseudo-AI declined first in both. The Gemma bridge remains structural-only: semantic status is blocked, with no held-out evaluation. Qwen 2B/4B/9B–12B and family-wide support remain unverified. | **Exact-artifact combined API smoke passed for Gemma 4 E2B Q4_K_M.** Pseudo-AI was tried first and declined; llama.cpp generation ran with Chimera structural fusion. Tuning-fit metrics do not verify semantic generalization. E4B and 31B remain unverified. |
| GGUF AI | **Exact-artifact combined smoke passed for Qwen3.5-0.8B Q4_K_M and Gemma 4 E2B Q4_K_M only.** This verifies the llama.cpp runtime plus Chimera bridge on those files, not standalone native-only generation or either wider family. Qwen 2B/4B/9B–12B remain unverified. | **Exact-artifact combined API smoke passed for Gemma 4 E2B Q4_K_M.** The exact embedded Jinja template rendered through the binding fallback after llama.cpp returned FFI `-1`; native load and active-graph inference were verified. Chimera coverage was structural only, not semantic. E4B and 31B remain unverified. |

The Pseudo-AI + GGUF cells describe one combined route: Pseudo-AI is tried first; when it declines, llama.cpp runs the selected GGUF graph while every prompt/generated token is also processed by the shared Chimera recipe and candidate scores are fused before sampling. This does not replace native GGUF attention or recurrence.

## Exact artifact evidence

| Artifact | Source | Quantization | Native llama.cpp load | Native generation/inference | Chimera alignment and combined generation | Scope |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B Q4_K_M (`/tmp/Qwen3.5-0.8B-Q4_K_M.gguf`; SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`) | Local file; upstream source unknown | Q4_K_M | **Verified** in the combined smoke | **Verified as the active llama.cpp graph during combined generation; no standalone native-only run** | **Direct and API Pseudo-AI-first smokes passed.** Complete class accounting: 116,749 shared-BPE text + 131,301 projected opaque text + 27 typed control/EOG + 243 `Unused` = 248,320. A pre-refactor smoke used 430 training/108 held-out anchors and reported input/output cosine 0.1152/0.0084; the weak result did not verify useful semantics. The current adapter reports tuning-fit-only metrics and keeps semantic status blocked. Ten generated tokens were all fused, including one stepped EOG. Q4_0 K/V applied (context 2,048; batch/microbatch 256). | This exact file and `/tmp/keimkern-typed-bridge-smoke.ckpt` only. No claim for 2B/4B/9B–12B or the wider family. |
| Qwen3.5-9B–12B | No local artifact tested | — | Unverified | Unverified | Unverified | Do not infer from the 0.8B result. |
| Gemma 4 E2B (`/tmp/gemma-4-E2B-it-Q4_K_M.gguf`; SHA-256 `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8`; approved 31B placeholder) | Local file; upstream source unknown | Q4_K_M | **Verified** in the combined API smoke | **Verified as the active llama.cpp graph during combined inference; no standalone native-only run** | **Combined API structural smoke passed** under `orion-synthexis`, with Pseudo-AI tried first and declining. The exact artifact Jinja template rendered via the binding fallback. Chimera took 23 steps; all 5 generated tokens were fused, including 1 EOG. Full vocabulary accounting: 138,723 mapped shared-BPE text + 123,403 projected opaque text + 18 typed special + 0 `Unused` = 262,144. Tuning-fit-only input/output cosine was 0.9947/0.9402 across 612 anchors; semantic verification remains **BLOCKED**, with no held-out evaluation. Q4_0 K/V context was created; auto settings were context 2,048, batch/microbatch 256, decode/batch threads 7/8. | Exact file and `/tmp/keimkern-typed-bridge-smoke.ckpt` only. E2B does not establish E4B or 31B support. |
| Gemma 4 E4B | No local artifact tested | — | Unverified | Unverified | Unverified | Exact-file load and bridge checks required. |
| Gemma 4 31B target | Not tested | — | Unverified | Unverified | Unverified | E2B placeholder results, if later obtained, remain E2B-only. |

## Token-interface guarantees

The byte-only universal tokenizer has a base token for every one of the 256 byte values and can round-trip arbitrary byte streams, including invalid UTF-8. That proves lossless tokenization, not a trained Chimera embedding for every byte. In the GGUF runtime, the interface therefore uses three explicit routes: complete shared-Keim-BPE sequences for encodable ordinary text; typed, artifact-scoped identities plus selected-row alignment for control/EOG; and an opaque, artifact-scoped identity carrying the exact source token ID and raw piece bytes plus selected-row alignment for ordinary text the Keim BPE cannot encode. No active token is replaced by the unknown ID. Only IDs explicitly marked `Unused` may be masked.

Both input and readout projections are learned from all selected ordinary shared-text tuning anchors. Reported cosine values are in-sample fit diagnostics; no held-out split or evaluation is run. Every active candidate must have a valid shared-BPE score or aligned readout row; missing candidates fail closed. Prompt/history and all sampled tokens, including EOG, must step through Chimera. A passing exact-artifact smoke verifies structural coverage/fusion only; semantic alignment remains blocked. The miniature tokenized checkpoint is an experiment fixture, not evidence of family compatibility.
