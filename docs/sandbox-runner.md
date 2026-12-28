# Isolated Studio checks — proposal status

The compiler/static-page disposable-copy Studio runner described in this document is a design proposal, not a verified implementation in this candidate. Do not claim that an Assistant-tab UI, disposable project copy, static HTML browser QA, or temporary workspace cleanup is available unless corresponding source is added and verified.

## Existing Project Tools browser workflow

Project Tools has a separate on-demand Playwright Test CLI workflow. On Linux, its verified configured executable and fixed argv run inside Bubblewrap with `--unshare-all`; it mounts the project/runtime filesystem read-only, hides the home directory and runtime sockets, and grants write access only to the project-local visual artifact directory and a disposable `/tmp`. Bubblewrap/user-namespace setup failures are inconclusive and never fall back to an unconfined run. The command is bounded by a five-minute timeout and 256 KiB stdout/stderr caps, does not install packages or browsers, and explicitly passes `--update-snapshots=none`.

This is not the static-page QA design described above: it does not make a disposable copy of the project, start a development server, select route/viewport matrices, or assert page visibility, layout, console, or network-request conditions. The network namespace denies external networking; loopback connectivity is not guaranteed. This containment is not a formally audited hostile-code sandbox or a substitute for a disposable VM.

## QEMU user-mode differential replay status

`vendor/craft-anything/crates/engine/src/tools/artifact_differential_lab.rs` establishes Bubblewrap `--unshare-all` before applying the QEMU process-count limit. The outer `prlimit` retains CPU, address-space, nofile, file-size, and core limits; an inner `prlimit --nproc=64:64` wraps QEMU after namespace setup. This avoids the earlier `Resource temporarily unavailable` failure, where the outer process-count cap prevented Bubblewrap from creating namespaces. There is no unbounded fallback.

Fresh focused engine filters passed: differential replay **10/10**, evidence graph **8/8**, dispatch persistence **3/3**, QEMU provenance/persistence/replay fixture **1/1**, and the corrected outer-`prlimit` assertion **1/1**. The QEMU integration test compiles a tiny disposable C fixture at runtime, executes a hash-matched pair under QEMU/Bubblewrap, verifies that the target observes `RLIMIT_NPROC=64:64`, captures syscalls, saves and reloads provenance-bound records, and replays the saved input against both artifacts. This verifies one synthetic case and saved-corpus replay, not broad production corpora, guest CPU/register/memory snapshots, or the full public tool/approval/persistence workflow.

The separate Bubblewrap no-egress probe passed: it showed an empty route table, absent egress sentinel, read-only sensitive mounts, denied hidden-home writes, and writable disposable temp. The lane captures output, exit status, and syscall traces; it does not capture guest CPU/register or memory snapshots.

## Storage and validation activity

The latest free-space reading, at **2026-12-28 04:25:27 -08:00**, was **9,664,303,104 bytes**. **10,000,000,000 bytes is a cleanup/check trigger, not a hard floor**: check free space below it, reclaim only clearly stale inactive generated outputs, and continue authorized work while monitoring for disk exhaustion. Active root and vendored targets remain preserved. The owner separately removed `/tmp/recurrent-feasibility-public` (~346 MiB); that cleanup is not part of the candidate patch. A later attempt to remove temporary logs stopped before deleting anything because `/proc/1/fd` could not be inspected; the logs remain.
