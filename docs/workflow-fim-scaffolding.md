# Workflow feature candidate: FIM autocomplete and deterministic scaffolding

> **Status and scope:** This document is design/use guidance for a local KeimKern coding-workflow feature candidate. It is not evidence that current KeimKern code implements any behavior described here. “Verified tool behavior” below summarizes the cited upstream documentation; “Recommendation” is proposed product behavior, not a claim about those tools or this codebase.

## 1. Fill-in-the-middle (FIM) editor autocomplete

### Verified tool behavior

- **llama.cpp server** documents `POST /infill` as code infilling: it accepts `input_prefix` and `input_suffix` and returns a predicted completion as a stream. It also accepts other completion options. This is a dedicated infill endpoint, distinct from ordinary prompt completion. [llama.cpp server: `POST /infill`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-infill-for-code-infilling)
- **vLLM online serving** documents an OpenAI-compatible Completions API and notes that the `suffix` parameter is only supported by models with fill-in-the-middle rendering (the docs give DeepSeek V4 as an example). Availability is conditional, not implied merely by exposing a completions endpoint. [vLLM Online Serving](https://docs.vllm.ai/en/stable/serving/online_serving/)
- **DeepSeek** documents FIM completion as completing between a supplied prefix and optional suffix through its beta completion API. [DeepSeek FIM Completion (Beta)](https://api-docs.deepseek.com/guides/fim_completion/)

### Recommendation

Treat FIM as a **separate, opt-in editor autocomplete capability**, not chat prompt concatenation. Keep it behind an explicit user setting/action and a dedicated editor completion path; do not route FIM through chat messages, chat templates, agent conversations, or tool-call orchestration.

Negotiate support per **backend and selected model/configuration** using documented capability metadata or a backend-specific, explicit capability response. A generic text-generation or completions endpoint is not proof of FIM support. Never infer support from a model name, family, or marketing label. If support is absent, unknown, or negotiation fails, FIM remains unavailable; do not synthesize a chat prompt or silently fall back to ordinary chat/completion.

For each request, capture the editor’s exact text before and after the insertion point as lossless prefix and suffix. Preserve their byte/text content and ordering; do not normalize, trim, rewrite, or drop the suffix. Bind the response to the document/version and cursor/request identity used to produce it. On cancellation, document edit, cursor/context change, or newer request, cancel when possible and discard any late or stale response.

Render a returned candidate only as a provisional, non-mutating suggestion. Require an explicit user accept action to insert it, with the insertion performed as one undoable editor operation. Dismissal or cancellation makes no document change. FIM must never write files on its own, apply a patch in the background, invoke tools, run commands, or trigger agent actions.

## 2. Deterministic project scaffolding

### Verified tool behavior

- **cargo-generate** can run Rhai scripts as template-expansion hooks (`init`, `pre`, `post`, and `final`); its documentation also describes hooks that can execute system commands and calls out security risks. Thus template expansion is not necessarily a passive file-copy operation. [cargo-generate: Init/Pre/Post/Final Scripts](https://cargo-generate.github.io/cargo-generate/templates/scripting.html)
- **degit** supports explicit refs and a cache-only option that avoids network access; its documentation also describes actions, force behavior, and destination handling. Cache-only controls where content is fetched from, not whether a preview is non-mutating or whether actions/overwrites are excluded. It is not, by itself, a dry-run guarantee. [degit usage](https://github.com/Rich-Harris/degit/blob/master/docs/USAGE.md)
- **GitHub template repositories** let users generate repositories with the template’s directory structure and files (and optionally other branches). This describes repository generation, not an application-level transactional preview/apply contract. [GitHub: Creating a template repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-template-repository)

### Recommendation

Prefer **local, bundled or user-installed templates** as the default source. Remote template retrieval must require a separate, explicit opt-in, including an intentional source/ref choice; do not fetch remote content as a side effect of browsing, previewing local templates, or ordinary project creation. Resolve the chosen template to an immutable revision before preview or generation (for remote sources, a commit/object identity rather than a moving branch/tag name), and use that same resolved revision throughout the operation.

Preview must be non-mutating: it may render the proposed file tree and report conflicts but must not create, modify, or delete target files, execute template hooks, install dependencies, or access the network. Validate every output path (including traversal and symlink hazards) and reject the entire operation if **any** destination path conflicts with existing content. Never overwrite or partially merge existing files.

On explicit apply, render into an isolated staging area first, validate the complete staged tree and conflict set again, then apply as one atomic operation where the filesystem permits. If validation or apply fails, leave the target unchanged; do not expose a partially generated tree. Record provenance sufficient to reproduce/audit the result: template identifier/source, immutable resolved revision, selected options, and a digest (e.g. cryptographic hash) of the resolved template inputs/output manifest.

By default, template handling is data-only: **no hooks or scripts, package installation, shell/system commands, or network access**. Any future exception should be an explicit, separately authorized, narrowly scoped trust decision with clear preview, consent, and audit behavior. In particular, recognizing cargo-generate Rhai hooks means a candidate must not execute them just because they exist; and a degit cache-only fetch is not a substitute for a non-mutating preview or conflict-safe staged apply.
