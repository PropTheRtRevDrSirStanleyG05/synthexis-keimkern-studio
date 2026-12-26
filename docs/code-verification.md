# Code verification (Phase 2, 2026-12-26)

All practical code-verification mechanisms, implemented as an **active
internal part of the Pseudo-AI architecture** — like calculator
grounding, **not a callable tool**. `CentralExecutive::finalize_answer`
(`src/pseudo_brain.rs`) detects fenced code blocks in every draft and
runs `crate::code_verify::verify_code` with a bounded budget before the
answer is finalized; the summary joins the attribution, entries join
`AnswerTrace.code_checks`, and verified traces are written to brain
Titans like calculator traces. The direct API runs full budgets.

Disable with `KEIMKERN_CODE_VERIFICATION=off` (also `0`/`false`), or
`CentralExecutive.code_verification = false`.

## Mechanisms (12 + license audit)

1. **Static analysis / lint** — tokenizer-level checks (string/comment
   aware): balanced delimiters, unterminated strings, unreachable code
   after `return`, duplicate definitions, assignment-in-condition, plus
   per-language lint rules (Python mutable defaults / bare `except`,
   Rust `unwrap`/`panic!`/`todo!`, C `gets`/`strcpy`/`sprintf`, Go
   discarded returns, Kotlin `!!`, Swift force-unwrap, SQL
   `DELETE`/`UPDATE` without `WHERE`, shell unquoted `rm -rf $VAR`,
   `curl | sh`, HTML unclosed tags / `<img>` without `alt`, CSS
   declarations without `:`, unknown WAT instructions, …).
2. **Type/shape inference** — declared type vs literal assignment,
   declared return type vs returned literal, call-site arity vs
   definition, WAT result/operand type mismatch, SQL INSERT
   column/value count. No compiler is invoked; this is shape inference.
3. **Generated unit tests** — spec examples (`add(2, 3) == 5`) executed
   in the sandbox. Without a spec, a characterization smoke run only
   (top level executes; probe calls) — explicitly not a correctness
   proof.
4. **Property-based testing with shrinking** — `property: EXPR` over
   generated `x, y`, counterexample shrunk toward `(0, 0)` to a minimal
   failing input.
5. **Fuzzing** — bounded seeded inputs (edge values included), crash
   classes captured (unexpected exceptions are findings; validation
   rejections like `TypeError`/`ValueError` are handled refusals),
   hangs attributed to the exact case via progress markers and
   contained by process-group kill.
6. **Differential testing** — candidate vs a supplied same-language
   reference implementation on seeded inputs; divergences reported
   with the input.
7. **Mutation testing** — operator/constant mutants of the candidate
   run against the spec examples (or characterization outputs);
   kill-rate score, weak tests flagged below 0.5.
8. **Contract verification** — `pre:` / `post:` / `invariant:` from the
   spec or code comments; tautologies and unknown identifiers caught
   statically, executed over generated inputs where executable.
9. **Symbolic execution / bounded constraint solving** — the return
   expression is solved over a bounded integer domain
   (`[-8,8]^n`, shrunk for more variables; combination count always
   stated): division-by-zero reachability, overflow, and
   `symbolic:`/`post:` counterexamples. Single-variable evaluation is
   cross-checked against `crate::calc_symbolic`. Bounded proof only —
   never claimed as full verification.
10. **Taint/security scan** — injection sinks per language (`eval`,
    `innerHTML`, SQL string concatenation, `shell=True`, `$_GET`,
    `loadstring`, …), unsafe APIs, and secret leakage (hardcoded
    `api_key`/`password` literals, AWS/GitHub token patterns, embedded
    private keys). Sink-pattern scan, not full dataflow analysis.
11. **Complexity/resource profiling** — static loop-nesting estimate
    everywhere; measured scaling (n = 300…2400, repeated to a timing
    floor) where executable and single-argument. A declared
    `complexity: O(n)` bound is checked against both.
12. **Coverage + regression canary + replay proof** — Python line
    coverage via `sys.settrace` under the generated tests; reachable-
    line estimate elsewhere (stated as such); spec examples re-run as
    a regression canary; deterministic replay proof hash over
    code + language + seed + mechanism outcomes (latencies excluded).

Plus **dependency/license audit** (`audit_manifest`, also via
`verify_code` on manifest input): Cargo.toml, package.json,
requirements.txt, go.mod, Gemfile, composer.json, pom.xml,
build.gradle text parsing. Missing/unknown licenses are flagged —
never assumed permissive (most manifests carry no per-dependency
license metadata; annotate `license: MIT` on the line to clear).
Copyleft is flagged as a policy item (permissive preferred), not a
correctness failure. No registry lookup is performed.

## Language × mechanism coverage

Execution honesty: only Python and JavaScript are executed (isolated
subprocess: `python3 -I` / `node`, cleared env, unique temp dir, nonce
sentinel, process-group kill, capped drained output — the
`architecture_additions::run_sandboxed` pattern). This is process
isolation, **not a kernel sandbox**: candidate code runs as the same
user with filesystem/network access unless the host wraps it.
TypeScript executes only when type stripping is trivially safe (simple
annotations; interfaces/enums/generics/casts make it static-only).
Shell, SQL, and WAT are static-only by design, as are all other
languages. Every mechanism result's evidence is prefixed
`execution-verified:` or `static-only:`.

| Language | static | type | unit | property | fuzz | diff | mutation | contract | symbolic | taint | complexity | coverage/replay | license |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| JavaScript | ✓ | ✓ | exec | exec | exec | exec | exec | exec | ✓ | ✓ | exec+static | canary+replay | manifest |
| TypeScript | ✓ | ✓ | exec* | exec* | exec* | exec* | exec* | exec* | ✓ | ✓ | exec*+static | canary+replay | manifest |
| Python | ✓ | ✓ | exec | exec | exec | exec | exec | exec | ✓ | ✓ | exec+static | line cov+canary+replay | manifest |
| Rust | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| C | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| C++ | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Java | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Kotlin | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| C# | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Go | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| PHP | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Ruby | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Swift | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| Lua | ✓ | ✓ | — | — | — | — | — | static | ✓ | ✓ | static | estimate+replay | manifest |
| SQL | ✓ | ✓ | — | — | — | — | — | static | —† | ✓ | static | estimate+replay | manifest |
| HTML/CSS | ✓ | ✓ | — | — | — | — | — | static | —† | ✓ | static | estimate+replay | manifest |
| Shell (bash) | ✓ | ✓ | — | — | — | — | — | static | —† | ✓ | static | estimate+replay | manifest |
| WebAssembly text | ✓ | ✓ | — | — | — | — | — | static | —† | ✓ | static | estimate+replay | manifest |

\* TypeScript execution only after trivially-safe type stripping;
otherwise static-only and labeled so.
† Symbolic needs a simple arithmetic `return` expression; skipped
with reason otherwise. `—` = skipped with an explicit static-only
reason, never silently passed.

## Labels (fail-closed)

- `verified-by-execution` — only when spec-example tests / property /
  differential / contract checks actually ran in the sandbox and
  passed. A characterization smoke run never earns this label.
- `static-checked` — static checks passed (plus at most a smoke run).
- `UNVERIFIED` — any mechanism failed, or a required check (static,
  type, taint, and unit tests when a spec was supplied) failed or was
  skipped.

## Spec DSL

Line-based, trusted caller input (expressions are embedded in the
harness for executable languages):

```text
add(2, 3) == 5                    example (also `add(2, 3) -> 5`)
property: add(x, y) == add(y, x)  generated x, y; shrunk on failure
pre: x > 0                        contract (param names bound)
post: result > x                  `result` bound
invariant: result >= 0
symbolic: result == x * x         bounded-domain constraint
complexity: O(n)                  declared bound
```

Contracts may also live in code comments (`// pre: …`, `# post: …`).

## Bounds (low RAM)

Code size cap (64 KiB default), findings cap (32), bounded fuzz /
property / mutation budgets, per-subprocess timeouts, deterministic
seeded RNG (`VerifyConfig.seed`). The finalize path uses
`VerifyConfig::bounded()` (static, type, unit-smoke, taint, symbolic,
complexity-static, license; 600 ms subprocess timeout; at most 3 code
blocks per answer) so answer latency stays bounded; full budgets are
available through the direct `verify_code` API. Reports carry
`resident_bytes` and a latency-excluded `proof_hash` for replay.

## Measured evidence

Per-language fixture table (seeded bug + clean snippet for all 18
languages) and per-mechanism tests live in `src/code_verify.rs`
(`cargo test --lib code_verify -- --nocapture` prints the table:
buggy caught-by mechanisms, clean label, latency; false positives).
