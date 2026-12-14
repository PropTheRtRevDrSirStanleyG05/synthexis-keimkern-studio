# Coding-agent knowledge distillation guide

Use this with Gemini, Arena.AI, GitHub Copilot, or another coding agent by pasting the prompt into the agent you already use. This repository does not assume any provider-specific export/API or integration.

For the full workflow and a copy-paste prompt, see [Community contribution PRs](community-contribution-prs.md). The required output is the versioned [knowledge-pack schema](../schemas/pseudo-ai-knowledge-pack-v1.schema.json), with records marked `candidate_unverified`. The agent may help draft exact-match Pseudo-AI knowledge and separate deterministic tests; it must not claim that its own score or review passed the app's local verifier.

Keep sources, executable tests, and caveats in each candidate record. Do not use private conversations or held-out/benchmark/evaluation answers as training contributions. Keep any tests or test results separate from the candidate records, and label whether they actually ran. A person must review each record and the final public PR contents before submission. No agent should upload or publish the pack automatically.
