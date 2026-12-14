# Curated OTA assets

Only files explicitly listed in `assets.json` are eligible for release. The list starts empty. Do not place raw conversations, private local memory, local checkpoints, or unreviewed user exports here. This directory is maintainer-curated release input, not a contribution upload location.

Store eligible files under `ota-assets/assets/`, then add an entry like one of these:

```json
{
  "id": "chimera-core-v1",
  "kind": "chimera_checkpoint",
  "file": "chimera/core.keimkern",
  "version": "1.0.0",
  "license": "MIT",
  "notes": "Reviewed compatible Chimera checkpoint",
  "min_app_version": "0.2.0",
  "checkpoint_magic": "KEIMKRN8"
}
```

```json
{
  "id": "pseudo-ai-reviewed-pack-v1",
  "kind": "pseudo_ai_knowledge_pack",
  "file": "pseudo-ai/reviewed-pack.json",
  "version": "1.0.0",
  "license": "CC-BY-4.0",
  "notes": "Explicitly reviewed, verifier-provenanced knowledge records",
  "min_app_version": "0.2.0",
  "knowledge_pack_format": "synthexis-pseudo-ai-knowledge-v1"
}
```

The release builder verifies checkpoint magic, validates Pseudo-AI pack structure, computes SHA-256 and size, copies only listed files, creates HTTPS release URLs, and signs the catalog. Checkpoints are limited to 2 GiB per GitHub Release asset; knowledge packs are limited to 2 MiB. Users still have to opt in to each asset in the app. Downloads remain staged separately: a knowledge pack is imported into Pseudo-AI only after a distinct **Install locally** action, while a Chimera checkpoint remains a staged file for separate user handling and does not replace an active checkpoint automatically. Installed knowledge packs retain their signed-catalog provenance, and users can remove them from the local community-knowledge store.
