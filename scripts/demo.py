#!/usr/bin/env python3
"""Smoke-test the current KeimKern Pseudo-AI API on loopback.

Builds the development binary unless --no-build is supplied, starts the
Pseudo-AI-only server, checks health/model discovery/chat completion, then stops it.

  python3 scripts/demo.py
  python3 scripts/demo.py --no-build --port 8877
  python3 scripts/demo.py --token YOUR_LOCAL_TOKEN

This is a local development check, not a release build.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "debug", "keimkern-studio")


def call(base, method, path, body=None, token=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as response:
        payload = json.loads(response.read())
    return payload, (time.perf_counter() - started) * 1000.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--no-build", action="store_true", help="use the existing development binary")
    parser.add_argument("--token", help="optional local API bearer token")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    if not args.no_build:
        print("building development binary (cargo build --bin keimkern-studio)…")
        env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin:") + os.environ.get("PATH", ""))
        subprocess.run(["cargo", "build", "--bin", "keimkern-studio"], cwd=ROOT, env=env, check=True)
    if not os.path.isfile(BIN):
        sys.exit(f"development binary missing: {BIN} (build it or omit --no-build)")

    command = [BIN, "--serve", f"127.0.0.1:{args.port}"]
    if args.token:
        command.extend(["--token", args.token])
    print(f"starting loopback Pseudo-AI API at {base}")
    server = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    passed = 0
    total = 0

    def check(name, request, predicate, describe):
        nonlocal passed, total
        total += 1
        try:
            payload, elapsed = request()
            ok = predicate(payload)
            detail = describe(payload)
        except Exception as error:  # report the failed check and continue to cleanup
            ok, elapsed, detail = False, 0.0, f"{type(error).__name__}: {error}"
        print(f"[{'ok' if ok else 'FAIL'}] {name:<24} {elapsed:8.1f} ms  {detail}")
        passed += int(ok)
        return ok

    try:
        health = None
        for _ in range(300):
            if server.poll() is not None:
                output = server.stdout.read() if server.stdout else ""
                sys.exit("server exited before becoming ready:\n" + output)
            try:
                health, elapsed = call(base, "GET", "/health", token=args.token)
                break
            except (OSError, urllib.error.URLError):
                time.sleep(0.1)
        if health is None:
            sys.exit("server did not answer /health within 30 seconds")
        check("health", lambda: (health, elapsed), lambda p: p.get("status") == "ok",
              lambda p: f"status={p.get('status')} backend={p.get('backend', 'PseudoOnly')}")
        check("model discovery", lambda: call(base, "GET", "/v1/models", token=args.token),
              lambda p: any(item.get("id") == "orion-synthexis" for item in p.get("data", [])),
              lambda p: "models=" + ", ".join(item.get("id", "?") for item in p.get("data", [])))
        check("Pseudo-AI chat", lambda: call(base, "POST", "/v1/chat/completions", {
                  "model": "orion-synthexis",
                  "messages": [{"role": "user", "content": "What is 15% of 200?"}],
                  "max_tokens": 64,
              }, token=args.token),
              lambda p: bool(p.get("choices")) and isinstance(
                  p["choices"][0].get("message", {}).get("content"), str),
              lambda p: "reply=" + repr(p.get("choices", [{}])[0].get("message", {}).get("content", ""))[:160])
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
    print(f"\n{passed}/{total} smoke checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
