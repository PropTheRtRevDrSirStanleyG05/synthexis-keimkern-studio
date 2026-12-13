#!/usr/bin/env python3
"""Synthexis KeimKern Studio — shippable demo, end to end.

Starts the Orion-Synthexis API (pseudo-AI + conversational + KeimKern
core generation + seeded-expert library), exercises every tier over
HTTP, measures latency and server RSS, then shuts the server down.

  python3 scripts/demo.py                 # build if needed, run demo
  python3 scripts/demo.py --no-build      # use existing release binary
  python3 scripts/demo.py --library DIR   # seeded-expert library dir
  python3 scripts/demo.py --port 8877 --keep-running

Stdlib only. Exit code 0 only if every step answered as expected.
See docs/demo.md for what each step proves and the honest limits.
"""
import argparse, json, os, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "release", "seedcore-lab")


def rss_kib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        payload = json.loads(r.read())
    return payload, (time.perf_counter() - t0) * 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", default=os.path.expanduser(
        "~/workspace/seedify-library"))
    ap.add_argument("--checkpoint", default=os.path.join(
        ROOT, "keimkern-scaled.ckpt"))
    ap.add_argument("--port", type=int, default=8877)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--keep-running", action="store_true",
                    help="leave the API up after the demo (Ctrl-C to stop)")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    rows, failures = [], []

    def step(name, fn, check):
        try:
            payload, ms = fn()
            ok, detail = check(payload)
        except Exception as e:  # noqa: BLE001 - demo reports, not hides
            ok, detail, ms = False, f"ERROR {e}", 0.0
        rows.append((name, ms, ok, detail))
        if not ok:
            failures.append(name)
        print(f"[{'ok' if ok else 'FAIL'}] {name:<34} {ms:8.1f} ms  {detail}")
        return payload if ok else None

    if not args.no_build:
        print("building release binary (cargo build --release --bin seedcore-lab)…")
        env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin:")
                   + os.environ.get("PATH", ""))
        t0 = time.perf_counter()
        subprocess.run(["cargo", "build", "--release", "--bin", "seedcore-lab"],
                       cwd=ROOT, env=env, check=True)
        print(f"build: {time.perf_counter() - t0:.1f}s")
    if not os.path.exists(BIN):
        sys.exit(f"binary missing: {BIN} (drop --no-build)")
    if not os.path.isdir(args.library):
        print(f"WARNING: library dir not found: {args.library} "
              "(expert steps will fail; pass --library DIR)")

    cmd = [BIN, "--serve", f"127.0.0.1:{args.port}",
           "--checkpoint", args.checkpoint, "--library", args.library]
    print("starting:", " ".join(cmd))
    t0 = time.perf_counter()
    server = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    try:
        health = None
        for _ in range(300):
            if server.poll() is not None:
                sys.exit("server exited early:\n" + server.stdout.read())
            try:
                health, _ = call(base, "GET", "/health")
                break
            except Exception:
                time.sleep(0.1)
        if health is None:
            sys.exit("server did not answer /health in 30s")
        startup_ms = (time.perf_counter() - t0) * 1000
        print(f"[ok] {'startup + /health':<34} {startup_ms:8.1f} ms  "
              f"experts={health.get('expert_count')} "
              f"library={health.get('library_bytes', 0) / 1e9:.2f} GB "
              f"pseudo_resident={health.get('pseudo_resident_bytes')} B "
              f"RSS={rss_kib(server.pid)} KiB")

        step("pseudo: symbolic math",
             lambda: call(base, "POST", "/v1/orion-synthexis/pseudo",
                          {"query": "what is sqrt(144) + 2^3"}),
             lambda p: (p["result"].get("answered") is True,
                        f"answer={p['result'].get('text')!r} "
                        f"tier={p['orion_synthexis']['tier']} "
                        f"wakes={p['orion_synthexis']['expert_wakes']}"))
        step("chat cascade answers pseudo-first",
             lambda: call(base, "POST", "/v1/chat/completions", {
                 "model": "orion-synthexis",
                 "messages": [{"role": "user", "content": "15% of 200"}]}),
             lambda p: (p["orion_synthexis"]["expert_wakes"] == 0,
                        f"reply={p['choices'][0]['message']['content']!r} "
                        f"tier={p['orion_synthexis']['tier']}"))
        step("conversational dialogue turn",
             lambda: call(base, "POST", "/v1/orion-synthexis/dialogue",
                          {"message": "hello, my name is Stanley",
                           "session_id": "demo"}),
             lambda p: (bool(p["result"].get("text") or p["result"]),
                        f"result={str(p['result'])[:110]}"))
        experts = step("seeded experts: list library",
             lambda: call(base, "GET", "/v1/orion-synthexis/experts"),
             lambda p: (p["count"] > 0,
                        f"count={p['count']} "
                        f"total={p['library_bytes'] / 1e9:.2f} GB "
                        f"errors={sum(1 for e in p['data'] if e['error'])}"))
        if experts:
            for e in sorted(experts["data"], key=lambda x: -x["bytes"])[:6]:
                print(f"     {e['id']:<38} {e['gib']:>6} GiB  {e['kind']:<14} "
                      f"layers={e['layers']} hidden={e['hidden']} "
                      f"mlp_only={e['mlp_only']} via={e['runnable_via']}")
        step("seeded experts: single-best select",
             lambda: call(base, "POST", "/v1/orion-synthexis/experts/select", {}),
             lambda p: (bool(p["selected"]["id"]),
                        f"selected={p['selected']['id']} ({p['reason']})"))
        step("seeded experts: select by query",
             lambda: call(base, "POST", "/v1/orion-synthexis/experts/select",
                          {"query": "spark"}),
             lambda p: ("spark" in p["selected"]["id"].lower(),
                        f"selected={p['selected']['id']} "
                        f"run: {p['selected']['run_command'][:100]}"))
        step("generation: KeimKern core (escalation)",
             lambda: call(base, "POST", "/v1/chat/completions", {
                 "model": "orion-synthexis", "cascade": False,
                 "messages": [{"role": "user",
                               "content": "The capital of France is"}],
                 "max_tokens": 16, "temperature": 0.0}),
             lambda p: (p["orion_synthexis"]["expert_wakes"] == 1,
                        f"tier={p['orion_synthexis']['tier']} "
                        f"reply={p['choices'][0]['message']['content'][:80]!r}"))
        step("tiers + counters",
             lambda: call(base, "GET", "/v1/orion-synthexis/tiers"),
             lambda p: (p["requests"] > 0,
                        f"requests={p['requests']} wakes={p['expert_wakes']} "
                        f"tier_counts={p['tier_counts']}"))
        print(f"server RSS at end: {rss_kib(server.pid)} KiB "
              f"({(rss_kib(server.pid) or 0) / 1024:.1f} MiB)")
        if args.keep_running:
            print(f"API left running at {base} — Ctrl-C to stop")
            server.wait()
    finally:
        if server.poll() is None and not args.keep_running:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
    print(f"\n{len(rows) - len(failures)}/{len(rows)} steps ok"
          + (f"; FAILED: {failures}" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
