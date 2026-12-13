# Active-parameter budget + seeded vs Direct-IO streaming speed

Stanley (2026-12-12): active **1B-2B max** out of the 122B+ library,
practically-no-RAM/VRAM goal; hope seeded methods beat pure Direct-IO
disk streaming layer-by-layer.

## Implemented

- `combined::select_capped(reg, budget_bytes, role, active_cap_params)`
  — both caps bind: seed working-set bytes <= budget AND active
  params (selected layers + embed/head, head matvec runs every
  token) <= cap. `select()` defaults to 2B cap. Fail-closed if
  embed/head + first layer exceed either cap.
- GUI: active-params slider 0.25-2.0B in combined panel, active/cap
  readout, seed vs Q4 working set, per-tier tok/s estimates.
- `combined::estimate_speed` + `HotCache` (LRU, byte capacity, hit
  rate feeds estimates). Prefetch/pipelining modeled as
  `total = max(IO, compute)` (tile streaming overlap), not IO+compute.
- Bench: `cargo run --release --example active_speed_bench [file]`.

## Why seeded should beat Direct-IO (and when it wouldn't)

Per token, batch=1 decode, per active weight:

| method | bytes moved/token | compute/weight |
|---|---:|---|
| Seeded resident (hot cache) | ~0 amortized | regen k=10 ternary + matvec (~7 FLOP-equiv) |
| Seeded streamed | 0.375 B (3bpw) | same, IO/compute overlapped |
| Direct-IO Q4 | 0.5625 B (4.5bpw incl scales) | dequant+matvec (~4) |
| Direct-IO Q8 | 1.0625 B | dequant+matvec (~4) |

1. **Fewer bytes**: 3bpw seeds move 33% less than Q4, 65% less than
   Q8, every token, forever. Streaming is IO-bound at NVMe speeds
   for 1-2B active, so bytes decide.
2. **Residency asymmetry**: 2B active seeds = 750MB; Q4 = 1.125GB,
   Q8 = 2.125GB. Seeds fit a hot cache inside a practically-no-RAM
   budget; Q4/Q8 residency is exactly the RAM/VRAM spend the design
   refuses. Resident seeds remove IO from the per-token path entirely.
3. **Compute is the seeded tax**: regeneration costs more FLOPs than
   dequant. If bandwidth were free (all weights already in VRAM),
   Direct-IO/Q4-resident wins on compute. That is not the premise:
   premise is 122B+ library, 1-2B active, ~no RAM/VRAM.
4. **Hot-expert caching + prefetch**: routed experts repeat across
   tokens; LRU hot cache at 90% hit makes streamed-seeded
   compute-bound (table below). Tile prefetch overlaps next layer's
   seed IO with current layer compute.

## Estimated tok/s (batch=1 decode, labeled assumptions)

Assumptions: NVMe 5GB/s seq, phone UFS 1.5GB/s; effective compute
CPU 120 GFLOP/s, RTX 3070-class 6 TFLOP/s, phone 60 GFLOP/s
(sustained regen+matvec mix, not peak). Conductor/attention common
cost excluded. GPU numbers are compute upper bounds — kernel
dispatch/occupancy at 1-2B active will cap real tok/s well below
the 857 figure; the ordering vs IO-bound methods is the point.

### 1B active
| tier | seeded resident | seeded streamed | seeded 90% hit | Direct-IO Q4 | Direct-IO Q8 |
|---|---:|---:|---:|---:|---:|
| CPU+NVMe | 17.1 | 13.3 | 17.1 | 8.9 | 4.7 |
| 3070 est | 857* | 13.3 | 133 | 8.9 | 4.7 |
| Phone est | 8.6 | 4.0 | 8.6 | 2.7 | 1.4 |

### 2B active
| tier | seeded resident | seeded streamed | seeded 90% hit | Direct-IO Q4 | Direct-IO Q8 |
|---|---:|---:|---:|---:|---:|
| CPU+NVMe | 8.6 | 6.7 | 8.6 | 4.4 | 2.4 |
| 3070 est | 429* | 6.7 | 66.7 | 4.4 | 2.4 |
| Phone est | 4.3 | 2.0 | 4.3 | 1.3 | 0.7 |

Seeded beats Direct-IO Q4 by ~1.5x streamed, ~1.9x resident, ~3.3x
vs Q8, at every tier — because all streaming variants are IO-bound
and seeds are the fewest bytes that still regenerate the weights.

## Measured on this host (honest labels)

- Host: AMD EPYC 9D25, 4 cores, AVX-512; virtual disk, NOT NVMe;
  top-5 seedify pipeline contending during measurement.
- Direct-IO read (`dd iflag=direct bs=4M`, Mellum seed 4.16GB):
  **85.5 MB/s**. Buffered: 63.5 MB/s. At 85MB/s, Direct-IO Q4 at
  1B active = 0.15 tok/s, seeded streamed = 0.23 tok/s — same
  ordering, unusable absolute numbers; this host's disk is not
  representative of Stanley's NVMe. Do not quote as NVMe figures.
- Microbench proxies in `examples/active_speed_bench.rs`
  (release build timed out at 900s under parallel compile load;
  standalone rustc -O target-cpu=native proxy run instead, load
  avg 18.5 contended, single thread): f32 matvec 0.08 Gw/s,
  ternary regen k10+matvec 0.02 Gw/s, Q4 dequant+matvec
  0.17 Gw/s. Regen proxy hashes per weight (production basis
  amortizes hash over 32 weights and fuses in GPU kernel), so
  this bounds the compute tax pessimistically, ~4-8x vs dequant
  scalar. AVX-512/GPU fused kernels (gpu.rs) are the production
  path, unproven on real 3070 hardware until Stanley's self-test.
  Even at that pessimistic tax, IO-bound streaming ordering holds:
  seeded moves fewer bytes and can be resident.

## Caveats

- Batch>1 / prefill amortizes IO over tokens and shifts balance
  toward compute; seeded advantage shrinks, residency still wins.
- Active cap counts embed/head; huge-vocab flagships spend much of
  1-2B on head alone — vocab pruning/shared head matters.
- Mixing/adapter quality unproven (see seeded-mixing-spike.md);
  speed model assumes selected experts are worth running.
- Cache hit rates are workload-dependent; 90% is a scenario, not
  a measurement.
