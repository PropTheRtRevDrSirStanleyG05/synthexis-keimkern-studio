# Chimera online learning: current behavior and remaining work

## What works now

The app/API flow selects and delivers the answer first, then queues a bounded post-answer update. Query and preceding answer context enter Chimera through the persisted common byte/event encoder. Known output scalars keep their checkpoint-native BPE IDs; scalars absent from that vocabulary use virtual UTF-8 byte targets scored with the encoder's persisted text-byte rows. This makes the online target codec lossless for valid text without substituting `<unk>`. BPTT and Adam update the Chimera model and common byte embeddings, with gradient clipping and best-evaluation snapshots. A staged checkpoint is validated and atomically published before live weights are swapped; failures preserve the last good checkpoint and live model. Existing during-generation TTT-E2E and JEPA updates remain separate.

The example caps common-byte context at 512 bytes, the answer at 2,048 Unicode scalars, and supervision at 24 output target IDs. Longer answers are therefore only partially supervised. Native BPE target IDs are unchanged; virtual byte candidates are added to the online-training softmax only when an answer needs fallback, so ordinary in-vocabulary online examples keep the previous softmax behavior.

The fallback reuses the existing common text-byte embeddings; it adds no dense output rows and does not renumber or resize the saved BPE vocabulary/head. Output version 1 is native BPE only. KEIMKRN6 version 2 records online byte-target training but still generates only native BPE. KEIMKRN7/v3 preserves the earlier trained-byte-only mode with a 256-bit eligibility mask. New online updates that use virtual byte targets now select output version 4 and save as KEIMKRN8; v4 scores all 256 byte IDs without requiring target supervision for each byte. The loader continues to enforce matching magic/version pairs, so KEIMKRN6 v1/v2, KEIMKRN7 v3, and KEIMKRN8 v4 retain distinct behavior.

For a KEIMKRN7/v3 checkpoint, generation appends logits only for byte IDs observed as online targets. A KEIMKRN8/v4 checkpoint scores every byte ID, including bytes never supervised; its greedy and streaming decoders still buffer partial UTF-8 sequences, emit only complete valid text, and feed emitted raw bytes back through the common input encoder. This makes unseen UTF-8 output representable, not guaranteed coherent. Tool-role generation remains constrained to complete ASCII JSON. KEIMKRN6/v1 or v2 checkpoints keep their old native-BPE candidate set; no dense output rows or BPE IDs are changed. API metadata reports the exact active generation representation and generic byte-generation availability, while the trained-byte-only flag remains specific to v3.

On successful publication, abandoned `.candidate-<this-process>-*.tmp` files for that checkpoint name are removed immediately. Matching candidate temp files older than 24 hours are also pruned. No per-message versioned checkpoint archive is produced; the canonical checkpoint is replaced atomically. User-named backups/snapshots are not deleted.

Focused tests cover lossless tokenizer fallback without changing legacy codec behavior, common-byte online inputs, output fallback gradients, v1/v2 native-only generation, KEIMKRN7 mask persistence and eligibility, KEIMKRN8 all-byte scoring and checkpoint loading, UTF-8 assembly, greedy and streaming generation of a scalar whose four bytes were unseen in supervision, native-BPE training, checkpoint transaction/rollback, and cleanup. `api_pseudo_answer_queues_and_persists_post_answer_update` checks the API's answer-first queue and generation-status metadata.

## GPU status

Core inference attempts cached wgpu dispatches for the State Matrix recurrence, the `COMP_TTT` fast-weight recurrence, KeimKern's distinct normalized-q/k Gated DeltaNet component recurrence, and the LIV depthwise token-step transform. Recurrent state remains in the existing CPU vectors; adapters, device limits, validation, and dispatch errors fall back to CPU. Narrow inference dispatches transfer inputs and read results back synchronously, so this is integration/correctness work rather than a speed claim or a fully GPU-resident inference path.

Selected backward components in the active trainer now also have optional GPU dispatch: masked cross-entropy/top-k-distillation logit gradients, dense output-head gradients, active recurrent JEPA predictor gradients, local State Matrix/TTT/Gated DeltaNet recurrence gradients, sequence-level LIV backward, and the ROSA/SuLoRA router-softmax derivative. Existing CPU equations remain the fallback and the training objective is unchanged. TTT hidden-state BPTT remains CPU-only; matrix recurrence gradients do not cross earlier recurrent states, and recurrent projection-weight gradients remain CPU-side. ROSA/SuLoRA's code, expert, and most input/matrix gradient work is CPU-computed. Most other active-trainer gradient production and assembly also remains CPU-side, so this is partial GPU backpropagation, not end-to-end GPU training. The active loops' optional averaging, global-norm clipping, and Adam kernels operate on prepared gradients/parameters; transfers and readback remain.

Focused shader and CPU-reference tests passed for dense backward (5), active JEPA (4), LIV backward (3), ROSA/SuLoRA backward (3), matrix recurrence (3), the TTT hidden-state CPU oracle/fallback (2), output-head logit gradients (4), and active-trainer GPU-preferred parity (1). GPU parity/dispatch tests ran on llvmpipe (`PHYSICAL_DEVICE_TYPE_CPU`), not a physical GPU. Fresh GPU-enabled and no-default-feature library checks pass. No RTX 3070 validation, physical-device memory/throughput measurement, or end-to-end GPU-training result is claimed.

## Verification commands

```sh
cargo test --lib --features gpu --no-fail-fast 'gpu::gpu_'
cargo test --lib --no-fail-fast lossless_fallback_round_trips_unseen_unicode_without_changing_legacy_ids
cargo test --lib --no-fail-fast online_turn
cargo test --lib --no-fail-fast api_pseudo_answer_queues_and_persists_post_answer_update
```

These exercise CPU tokenizer/training behavior, lossless byte supervision, versioned checkpoint persistence, byte-generation eligibility/UTF-8 handling, and API queueing; they do not establish integrated GPU execution.
