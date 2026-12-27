# Contribute reviewed knowledge to Pseudo-AI

This workflow turns selected examples into **reviewable knowledge-pack records**. It does not train large weights, upload chats, submit a PR, or automatically merge anything. The app's default-on aggregate counters are diagnostics only; they do not teach Pseudo-AI.

## From the app to a local pack

1. In **Community contributions**, choose **Refresh queue from local verified memory**. This reads the app's local Pseudo-AI generation memory, which contains exact questions and answers that passed the local verifier.
2. Inspect each exact question, answer, source category, and verifier score. Newly imported records are unchecked. Add a provenance note, evidence (one source, citation, or test per line), and caveats/uncertainty. Select only records you personally want to share. Delete any candidate you do not want in the queue; that does not remove it from local Pseudo-AI memory.
3. Choose **Export selected knowledge records locally**. The app writes a separate versioned JSON pack containing only selected records. Nothing is transmitted. The full memory snapshot, unselected records, local model names, paths, checkpoints, and account/device identifiers are excluded.
4. Open the exported JSON yourself and review every field. A PR makes the submitted pack public in the repository and may preserve it in Git history. Remove anything private, identifying, licensed incompatibly, confidential, or copied from a chat that was not meant for public release.

The settings toggle remains on by default. Turning it off clears staged counters and queued records, but leaves the separate local Pseudo-AI memory unchanged.

## User-submitted pull request

After inspecting the file, create a branch and add the pack under `community-contributions/packs/` with a descriptive filename such as `bounded-rust-ownership.json`. Commit and submit the pull request yourself through your normal Git workflow or GitHub. The app does not open a browser, authenticate, upload files, or create a PR.

The repository's `Knowledge pack` PR template asks you to confirm that you reviewed the content and have the right to submit it. A read-only GitHub Actions check validates pack structure and bounds; it does not approve factual correctness, privacy, licensing, or safety. Maintainers review the evidence and caveats, reproduce relevant tests, check for sensitive or memorized text, and keep contribution data separate from a **clean held-out evaluation set**. Merging the reviewed PR into `main` is the explicit acceptance action; there is no separate upload or signing step for the merged-pack feed. The public Pseudo-AI service polls `main` every six hours by default when its public profile runs; operators can opt out with `KEIMKERN_AUTO_IMPORT_COMMUNITY_PACKS=0`. Each poll pins to one commit and imports only schema-valid records with a well-formed `local_verifier_passed` attestation. The importer validates the declared verifier id and score but does not rerun the original answer verifier; maintainer review and merge approve the content. `candidate_unverified` records remain inactive. Removing a merged pack from `main` retracts it on the next successful poll.

The desktop app also has a merged-pack sync in **Library updates**. Automatic sync is on by default; the app checks the repository when that panel is first opened and every six hours while the panel remains open. Turn off **Automatically sync merged community packs on this device** to stop future automatic checks, or remove installed packs individually. Sync fetches public pack files only: it does not upload chats, local models, or private checkpoints. The app validates each pack's schema and declared verifier-attestation fields, but does not rerun the original answer verifier. It imports records with a valid `local_verifier_passed` attestation into the separate local community store, which a running local Pseudo-AI API refreshes before answering. This changes exact-question retrieval only—it does not train or update shared model weights. The signed catalog still applies to release assets and checkpoint downloads. All contributions are public repository content under the project's MIT license after merge. Maintainer review remains responsible for factual correctness, privacy, licensing, and safety; structural and attestation checks alone are not that review.

## Pack format

The schema is [`schemas/pseudo-ai-knowledge-pack-v1.schema.json`](../schemas/pseudo-ai-knowledge-pack-v1.schema.json). Each record contains:

- `question` and `answer`: the exact proposed Pseudo-AI entry.
- `source`: `pseudo_ai`, `chimera`, `gguf`, `external_api`, `frontier_agent`, `human_authored`, or `other`. Do not put a local model filename or path here.
- `provenance`: how the content was produced and reviewed, without private account details.
- `evidence`: one or more citations, source paths, or executable-test references. Do not say a test passed unless it actually ran; include the command/result or mark it as proposed/not run.
- `caveats`: known uncertainty, scope, and cases where the answer may not apply.
- `verification`: either a `local_verifier_passed` attestation with the fixed verifier id and recorded score, or `candidate_unverified` with no verifier id or score. Importers check the attestation fields; they do not rerun the original verifier. The PR merge review is the approval boundary for the public content.

Coding agents must never claim that their own review equals the app's local verifier. Agent-generated knowledge is `candidate_unverified` until an independent local/maintainer review establishes otherwise; only use a `local_verifier_passed` attestation if that check actually ran and the attested score is accurate. The pack format intentionally has no user/account/device identity, full chat, raw session memory, checkpoint, or model-path fields.

## Copy-paste prompt for Gemini, Arena.AI, Copilot, or another coding agent

These are prompts to paste into whichever coding agent you choose. The project does not assume or depend on any provider-specific export, API, or account feature.

```text
Help prepare a small, reviewable Pseudo-AI knowledge contribution for the Synthexis KeimKern Studio repository. Here, “train Pseudo-AI” means propose exact-match knowledge-pack records and relevant deterministic tests; do not train or modify model weights.

Use only repository files and sources I explicitly provide or that are public project documentation. Do not inspect private chat logs, environment variables, credentials, personal folders, local model files/checkpoints, or hidden/private evaluation data. Do not upload, publish, open a pull request, or use any provider-specific API. Do not copy a private conversation into a record.

Produce 1–5 concise, generic candidate records in JSON matching schemas/pseudo-ai-knowledge-pack-v1.schema.json. Use:
- format = "synthexis-pseudo-ai-knowledge-v1", version = 1;
- source = "frontier_agent" (or "human_authored" if I wrote the content myself);
- verification = {"status":"candidate_unverified"}; do not invent a verifier id or score;
- provenance that identifies this as agent-assisted draft work and summarizes the public/repository sources used, without personal/account data;
- evidence with exact public URLs, repository paths/line ranges, or test names/commands for each material claim;
- caveats that state uncertainty, scope, and what was not checked.

Do not treat training contributions as assessments. Never use held-out, benchmark, regression, or clean assessment examples/answers as contribution records. If the repository labels a corpus or result as held-out/private/evaluation, do not read or reuse it. Keep proposed implementation tests in a separate test file or test-plan section; do not place test answers in the contribution pack. Do not claim a test ran unless you actually ran it and can report the exact command and result. If evidence is missing, ask for it or omit the claim rather than guessing.

Before returning the JSON, validate that every record has exact question/answer text, provenance, at least one evidence item, caveats, and candidate_unverified status. Return the JSON pack and a short per-record review note; make no repository or network changes.
```

### Optional coding-agent test prompt

```text
For the candidate knowledge records I provide, propose small deterministic unit tests for the exact input/output behavior and the relevant edge cases. Keep these tests separate from the contribution pack and from all held-out assessment data. Cite the test file and command; clearly label tests as proposed unless actually run. Do not modify checkpoints, train large weights, inspect private chats, or submit/upload anything. Report what the tests do not establish.
```

## Example candidate record

This is an illustrative record only, not a repository contribution. Replace it with independently checked content and real evidence before submitting a pack.

```json
{
  "format": "synthexis-pseudo-ai-knowledge-v1",
  "version": 1,
  "records": [
    {
      "question": "Do aggregate generation counters teach Pseudo-AI knowledge?",
      "answer": "No. They are usage diagnostics; knowledge records are a separate reviewed contribution path.",
      "source": "frontier_agent",
      "provenance": "Illustrative agent-assisted summary of the contribution UI and store implementation.",
      "evidence": ["src/community_contributions_ui.rs", "src/community_contributions.rs"],
      "caveats": "Repository implementation can change; this has not been independently evaluated as a user-facing answer.",
      "verification": {"status": "candidate_unverified"}
    }
  ]
}
```
