# General clustering + hardware optimization

App-level clustering logic (the custom OS project owns appliance/boot
concerns; this is the universal in-app layer). Any device that can report
or be probed for capabilities can join the pool — Stanley's fleet gets
named profiles with known quirks, unknown devices get a generic profile
built purely from probe data.

## Discovery / transports
Node registry with heartbeat + TTL expiry (expiry triggers hot-swap).
Transports: ADB forwarding (zero-install phone nodes, wired preferred),
USB NCM gadget ethernet, mDNS (`_keimkern._tcp`) LAN discovery,
WireGuard overlay for remote nodes, plain LAN TCP, and local/simulated.
Parsers for `adb devices` output and mDNS announcements included.

## Capability probe
RAM (physical only), VRAM, memory bandwidth + dense matvec benchmark
(bounded ~16 MiB traffic, cheap on weak nodes), ISA features
(AVX/AVX2/AVX-512/FMA, NEON/SDOT/SVE), arch/OS/cores. Kernel path is
selected from actual ISA — never AVX kernels on the N4000 (no AVX),
AVX1 path on i3-class, NEON+SDOT int8 path on ARM phones/tablets with
dot-product, plain NEON on Cortex-A53 devices (no SDOT).

## Fleet profiles
Existing fleet (kept): HP Stream N4000 4 GB (scalar, weak specialist),
i9 + RTX 3070 8 GB + 16 GB (anchor), generic i3 AVX1 class, Lenovo
Duet 5 8 GB ChromeOS (NEON+SDOT), Pixel 7 Pro (wired ADB), moto g
stylus 5G 2025 (RAM Boost virtual RAM excluded). Generic unknown =
probe-only, conservative allocation (universal support).

### Exact hardware profiles
Usable RAM = physical − conservative OS/app planning reserve (probe
RAM always wins over the template; see auto-classify). Link = usable
rate on the preferred transport, not the port ceiling.

| Device | SoC / GPU | RAM → usable | ISA / kernel | USB ceiling → cluster link | Role |
|---|---|---|---|---|---|
| Lenovo Phaser 360 Chromebook (board phaser360/C340-11) | Celeron N4000 2C/2T / UHD 600 | 4 GB → 3.0 GB | no AVX → scalar | USB 3.1 Gen 1 5 Gbps → Wi-Fi ac mDNS ~0.40 Gbps | weak specialist |
| OnePlus Nord N200 DE2118 | Snapdragon 480 (2×A76+6×A55) / Adreno 619 | 4 GB → 2.75 GB | NEON+SDOT → neon-sdot | USB-C 2.0 0.48 Gbps → wired ADB ~0.30 Gbps | weak specialist |
| Samsung Galaxy Tab A7 Lite (SM-T220/T225) | Helio P22T MT8768T (8×A53) / PowerVR GE8320 | 3 GB → 2.0 GB (4 GB variant → 2.75 GB) | NEON, **no SDOT** (A53) → neon | USB-C 2.0 0.48 Gbps → wired ADB ~0.30 Gbps | weak specialist |
| Honor P20 Lite ANE-LX3 | Kirin 659 (8×A53) / Mali-T830 MP2 | 4 GB → 2.75 GB | NEON, **no SDOT** (A53) → neon | USB-C 2.0 0.48 Gbps → wired ADB ~0.30 Gbps | weak specialist |
| Dell OptiPlex 3010 | Core i3-3220 2C/4T / HD 2500 | 16 GB → 14.0 GB | AVX1, no AVX2/FMA → avx1 | USB 2.0 only → Gigabit Ethernet ~0.94 Gbps | MoE vault, dense cap 2 GB |

Quirks that matter:
- **Phaser 360**: same N4000 silicon as the HP Stream (no AVX, scalar
  kernels, staged binaries must not require AVX). Ports are USB 3.1
  Gen 1, but ChromeOS USB gadget/NCM is not assumed — the cluster link
  is Wi-Fi 802.11ac via mDNS unless gadget mode is proven on-device.
- **Nord N200**: the SDOT int8 path is its strength, but the device
  port is USB 2.0 despite the Snapdragon 480 — wired ADB tops out
  around 0.30 Gbps usable. Small RAM + slow link = specialist /
  small cold-expert holder, not a dense host.
- **Tab A7 Lite**: Cortex-A53 has no dot-product instruction, so no
  SDOT int8 kernels — plain NEON only. Profile defaults to the 3 GB
  variant floor; a probe reporting 4 GB upgrades usable to 2.75 GB.
  Samsung RAM Plus virtual RAM is never counted.
- **P20 Lite ANE-LX3**: also A53/NEON-only, and this variant's Wi-Fi
  is 802.11b/g/n 2.4 GHz only (no 5 GHz ac) — wired ADB is the only
  sane cluster link.
- **OptiPlex 3010**: big RAM, slow AVX1-only CPU (no AVX2 integer
  vectors, no FMA). It is the MoE vault: cold experts live there,
  total dense shard bytes are capped at 2 GB when a stronger node
  exists (a lone OptiPlex can still host a whole model). Link is
  Gigabit Ethernet; all USB ports are USB 2.0. The 16 GB figure is
  as-installed and above Dell's rated 8 GB maximum for this chassis —
  if the probe reports 8 GB, 8 GB is what the pool gets.

## Auto-classify
`classify_signature` matches reported identity strings first
(model/board tokens are exact: `phaser360`, `DE2118`, `SM-T220/T225`,
`ANE-LX3`, `OptiPlex 3010`), then caps-guarded SoC/CPU tokens
(`celeron n4000` only counts as Phaser under ChromeOS — under Linux
it is the HP Stream; `snapdragon 480` needs Android+SDOT+≤4.5 GB;
`helio p22t`/`kirin 659` need Android+NEON-no-SDOT; `i3-3220` needs
AVX1-without-AVX2/FMA). Caps-only `classify` is the fallback heuristic:
ChromeOS N4000 → Phaser, Linux N4000 → HP Stream, AVX1 ≥12 GB →
OptiPlex, AVX1 smaller → generic i3 class, 4 GB SDOT Android →
Nord class, 3 GB A53 Android → Tab A7 Lite floor. Caps alone cannot
separate a 4 GB Tab A7 Lite from the P20 Lite, so that case stays
generic-unknown until a model/SoC string arrives — no guessing exact
identities. `profile_from_probe` then applies probe truth: probed RAM
replaces the template, probed ISA is intersected with the profile ISA
(a kernel path the probe does not confirm is never selected), and a
measured link rate wins over the profile default.

## Tensor-split allocator
Weighted by usable RAM × √bandwidth × √benchmark × ISA speed,
capacity-capped per node, with profile-role steering on top:
dense/hot shards go anchor → general → MoE vault → weak, cold experts
go vault → weak → general → anchor (preserve VRAM/hot capacity), and
Pseudo-AI/router/embedding specialists go to weak nodes first.
Dense/hot shards never land on weak/weak-specialist nodes when a
strong node exists; the vault's 2 GB dense cap binds only when a
non-vault strong node exists. Placement is depth-first with
backtracking (greedy order is preference, not a hard assignment), so
fragmented-but-feasible packings still place. Over-pool or
unplaceable shards fail closed with a reason.

## Guards and defaults
- **No-swap / RAM-Boost guard:** swap and phone virtual RAM are never
  counted as usable pool; warnings surface in every plan (as do
  scalar-kernel and MoE-vault dense-cap notes).
- **Q4 KV default:** 4-bit KV cache, context scaled from pool headroom
  after weights (Q8 only when headroom > 48 GB).
- **Tier by pool:** pseudo ≤2 GB, small ≤6, mid ≤16, large ≤36, XL above.
- **Pre-cache:** shard fetch order largest-first with per-node ETA from
  usable link bandwidth (exact profiles carry measured-style link
  rates, e.g. 0.30 Gbps wired-ADB vs 0.94 Gbps OptiPlex GbE), so
  shards arrive before first token needs them.

## Hot-swap
Re-placement only at turn boundaries, with cooldown hysteresis (flaky
links don't thrash placement); node loss overrides both. Checkpoint
(`KEIMCLU1`, checksummed, fail-closed) carries plan + session state
across swaps.

## API / GUI
- `GET /v1/orion-synthexis/cluster` — transports, fleet pool, tier,
  local probe.
- `POST /v1/orion-synthexis/cluster/plan` — `{shards:[{name,bytes,
  kind,hotness}]}` → tensor-split plan + pre-cache order.
- GUI cluster panel under the GPU panel: fleet preview (role, usable
  RAM, kernel, link per node) + local probe.

## Honest limits
Simulated fleet until real nodes announce (the preview sums all 11
catalogued devices; remove absent ones from the registry for a real
pool figure); bandwidth/benchmark/link figures for exact profiles are
conservative planning values until measured per-node; allocator is
placement logic, the distributed execution transport (shard RPC) rides
the existing API/ADB forwarding paths and needs Stanley's hardware to
prove.
