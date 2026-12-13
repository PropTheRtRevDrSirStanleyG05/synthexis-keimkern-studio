# Conductor checkpoint pause — 2026-12-12 (resume next week)

Stanley, 2026-12-12 22:49 PST: save the checkpoint for next week; the
release ships pseudo-AI-first and does not ship with the seeded AI, so
conductor mixing work pauses here. Nothing pushed.

## State at pause

- Process stopped cleanly (SIGTERM) during the LM-loss arm.
  Command that was running:
  `python3 -u examples/conductor_host_ppl.py --skip-gradcheck --arms delta,lm,jepa --lm-lr 0.0015 --lm-name LM-loss-lr1.5e-3 --tokens 10240`
- Last checkpointed snapshot: **LM-loss-lr1.5e-3 @ 5,120 tokens**,
  prose PPL **48.79**, code PPL **6.91**, gate mean 0.953.
  Training had reached the 7,680-token step (train loss 5.360) but
  snapshots are only written at 192/384/768/2048/5120/10240, so
  resume redoes 5,120 → 10,240. No checkpoint file was mid-write.
- Mixing still does **not** beat single-best (prose 13.90 / code 3.71).
- delta-TTT arm is complete to 10,240 tokens (prose 32.32 / code 6.42).
- LM-loss-lr1.5e-3+JEPA arm checkpointed to 2,048 tokens
  (prose 59.51 / code 10.31); it runs after the LM arm finishes.

## Preserved files (outside the repo, not pushed)

`~/workspace/keimkern-conductor-pause-2026-12-12/` (78 MB):

- `checkpoints/` — all 18 `ckpt_*.npz` (4,445,302 B each):
  delta-TTT to 10240, LM-loss to 768, LM-loss-lr1.5e-3 to 5120,
  LM-loss-lr1.5e-3+JEPA to 2048.
- `results.json` — all arm/snapshot PPLs, JEPA energies/alphas, bytes.
- `corpus-ids.npy` — cached adaptation corpus token ids.
- `logs/` — run logs incl. `run_10k3.log` (the paused run).
- `SHA256SUMS`, `MANIFEST.md`.

Originals also remain in `~/workspace/.scratch-conductor-host/`
(checkpoints/results/logs) and `~/workspace/.scratch-conductor-train/`
(corpus-ids.npy) — the script resumes from those paths directly.
Do not let storage reclaims delete either location before resume.

Inputs the script needs at resume (already in the library, held back
from the release push with the other seeds):
`seedify-library/teachers/SmolLM2-135M/SmolLM2-135M-6bpw.keimseed`,
`seedify-library/SmolLM-135M.keimseed`, tokenizer beside the teacher.

## Resume instructions (next week)

```bash
cd ~/workspace/research/synthexis-keimkern-studio
# if scratch was cleaned, restore first:
#   mkdir -p ~/workspace/.scratch-conductor-host ~/workspace/.scratch-conductor-train
#   cp ~/workspace/keimkern-conductor-pause-2026-12-12/checkpoints/*.npz \
#      ~/workspace/keimkern-conductor-pause-2026-12-12/results.json \
#      ~/workspace/.scratch-conductor-host/
#   cp ~/workspace/keimkern-conductor-pause-2026-12-12/corpus-ids.npy \
#      ~/workspace/.scratch-conductor-train/
python3 -u examples/conductor_host_ppl.py --skip-gradcheck \
  --arms delta,lm,jepa --lm-lr 0.0015 \
  --lm-name LM-loss-lr1.5e-3 --tokens 10240
```

The script auto-resumes each arm from its highest-token checkpoint
(replay/Adam state resets — known, already the behaviour between the
runs that produced these checkpoints) and merges prior `results.json`
arms. Expected remaining work: LM arm 5,120 → 10,240, then JEPA arm
2,048 → 10,240, then routed evals. CPU-bound on this host
(~17 min per 2,560 LM tokens observed); Stanley's RTX 3070 or an
uncontended host is the faster path. Flagship pipeline
(Ornith → Gemma → SenseNova) is likewise paused for next week.
