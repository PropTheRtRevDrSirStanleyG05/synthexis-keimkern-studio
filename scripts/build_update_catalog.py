#!/usr/bin/env python3
"""Build a signed OTA catalog from explicitly curated repository assets.

Required environment only when assets are listed in the manifest:
  KEIMKERN_UPDATE_SIGNING_SEED_HEX: Ed25519 32-byte seed, 64 lowercase hex chars.
  KEIMKERN_UPDATE_PUBLIC_KEY_HEX: matching Ed25519 public key, 64 lowercase hex chars.

Input assets are read only from ota-assets/assets.json and files below
ota-assets/assets/. No user data, local memory, or checkpoints are discovered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path, PurePosixPath
from urllib.parse import quote

DOMAIN = b"Synthexis KeimKern update catalog signature v1\0"
CATALOG_FORMAT = "synthexis-update-catalog-v1"
SIGNED_FORMAT = "synthexis-signed-update-v1"
PACK_FORMAT = "synthexis-pseudo-ai-knowledge-v1"
MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024 * 1024
MAX_PACK_BYTES = 2 * 1024 * 1024
MAX_CATALOG_ASSETS = 1024
MAX_CATALOG_BYTES = 1024 * 1024
MAX_CATALOG_LIFETIME = 30 * 24 * 60 * 60


def fail(message: str) -> "NoReturn":
    raise SystemExit(f"update catalog: {message}")


def semver_triplet(value: str) -> tuple[int, int, int] | None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value):
        return None
    return tuple(int(part) for part in value.split("."))  # type: ignore[return-value]


def safe_id(value: object) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 64 and re.fullmatch(r"[A-Za-z0-9._-]+", value) is not None


def safe_version(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", value)[:64]


def read_asset(root: Path, relative: object) -> tuple[Path, int, str]:
    if not isinstance(relative, str) or not relative:
        fail("each asset needs a relative file path")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        fail(f"asset path must stay under ota-assets/assets: {relative!r}")
    path = (root / Path(*pure.parts)).resolve(strict=True)
    if not path.is_file() or not path.is_relative_to(root.resolve()):
        fail(f"asset is not a regular file under the curated asset directory: {relative!r}")
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return path, size, digest.hexdigest()


def validate_knowledge_pack(path: Path, size: int) -> None:
    if size == 0 or size > MAX_PACK_BYTES:
        fail("Pseudo-AI knowledge packs must be 1 byte–2 MiB")
    try:
        pack = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: fail(f"invalid JSON numeric constant {value}"),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        fail(f"invalid Pseudo-AI knowledge-pack JSON: {error}")
    records = pack.get("records") if isinstance(pack, dict) else None
    if (
        not isinstance(pack, dict)
        or set(pack) != {"format", "version", "records"}
        or pack.get("format") != PACK_FORMAT
        or type(pack.get("version")) is not int
        or pack.get("version") != 1
    ):
        fail("Pseudo-AI asset must use the supported v1 knowledge-pack format")
    if not isinstance(records, list) or not 1 <= len(records) <= 512:
        fail("knowledge pack must contain 1–512 records")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {
            "question", "answer", "source", "provenance", "evidence", "caveats", "verification"
        }:
            fail(f"knowledge record {index} is not an object")
        question = record.get("question")
        if not isinstance(question, str) or not question.strip() or len(question.encode("utf-8")) > 4096:
            fail(f"knowledge record {index} has an invalid question")
        answer = record.get("answer")
        if not isinstance(answer, str) or not answer.strip() or len(answer.encode("utf-8")) > 24 * 1024:
            fail(f"knowledge record {index} has an invalid answer")
        if record.get("source") not in {"pseudo_ai", "chimera", "gguf", "external_api", "frontier_agent", "human_authored", "other"}:
            fail(f"knowledge record {index} has an unsupported source")
        provenance = record.get("provenance")
        if not isinstance(provenance, str) or not provenance.strip() or len(provenance.encode("utf-8")) > 8192:
            fail(f"knowledge record {index} has invalid provenance")
        caveats = record.get("caveats")
        if not isinstance(caveats, str) or not caveats.strip() or len(caveats.encode("utf-8")) > 8192:
            fail(f"knowledge record {index} has invalid caveats")
        evidence = record.get("evidence")
        if (
            not isinstance(evidence, list)
            or not 1 <= len(evidence) <= 32
            or any(
                not isinstance(item, str)
                or not item.strip()
                or len(item.encode("utf-8")) > 8192
                for item in evidence
            )
        ):
            fail(f"knowledge record {index} has invalid evidence")
        verification = record.get("verification")
        if not isinstance(verification, dict) or not set(verification).issubset(
            {"status", "verifier_id", "score"}
        ):
            fail(f"knowledge record {index} has invalid verification metadata")
        if verification.get("status") == "local_verifier_passed":
            score = verification.get("score")
            if (
                type(score) not in (int, float)
                or not math.isfinite(float(score))
                or not 0.8 <= score <= 1.0
                or verification.get("verifier_id") != "synthexis-local-verifier-v1"
            ):
                fail(f"knowledge record {index} has invalid verifier provenance")
        elif verification.get("status") == "candidate_unverified":
            if verification.get("score") is not None or verification.get("verifier_id") is not None:
                fail(f"knowledge record {index} has inconsistent unverified metadata")
        else:
            fail(f"knowledge record {index} has an unsupported verification status")


def load_signing_key() -> tuple[bytes, bytes, str]:
    seed_hex = os.environ.get("KEIMKERN_UPDATE_SIGNING_SEED_HEX", "")
    public_hex = os.environ.get("KEIMKERN_UPDATE_PUBLIC_KEY_HEX", "")
    if not re.fullmatch(r"[0-9a-f]{64}", seed_hex):
        fail("GitHub Actions secret KEIMKERN_UPDATE_SIGNING_SEED_HEX must be 64 lowercase hex characters")
    if not re.fullmatch(r"[0-9a-f]{64}", public_hex):
        fail("GitHub Actions variable KEIMKERN_UPDATE_PUBLIC_KEY_HEX must be 64 lowercase hex characters")
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        fail("install cryptography (the release workflow pins this dependency)")
    private = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(seed_hex))
    public = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    if public.hex() != public_hex:
        fail("configured signing seed does not match KEIMKERN_UPDATE_PUBLIC_KEY_HEX")
    key_id = "keimkern-ed25519-" + hashlib.sha256(public).hexdigest()[:24]
    return private.sign, public, key_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--channel", choices=("stable", "preview"), default="stable")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        fail("repository must be OWNER/REPOSITORY")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag) or ".." in args.tag:
        fail("release tag contains unsafe characters")

    root = args.assets_dir.resolve(strict=True)
    manifest_path = root / "assets.json"
    try:
        config = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        fail(f"could not read curated assets.json: {error}")
    if (
        not isinstance(config, dict)
        or set(config) != {"assets"}
        or not isinstance(config.get("assets"), list)
    ):
        fail("assets.json must contain an assets array")
    if len(config["assets"]) > MAX_CATALOG_ASSETS:
        fail("assets.json contains too many assets")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        fail("output directory must be empty so stale/unlisted assets cannot enter a release")
    if not config["assets"]:
        print("No curated OTA assets; no signed catalog emitted and no signing key required.")
        return

    sign, public_key, key_id = load_signing_key()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog_assets = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for entry in config["assets"]:
        if not isinstance(entry, dict):
            fail("each assets.json entry must be an object")
        asset_id = entry.get("id")
        kind = entry.get("kind")
        allowed_fields = {
            "id", "kind", "file", "version", "license", "notes", "min_app_version"
        }
        if kind == "chimera_checkpoint":
            allowed_fields.add("checkpoint_magic")
        elif kind == "pseudo_ai_knowledge_pack":
            allowed_fields.add("knowledge_pack_format")
        if set(entry) - allowed_fields:
            fail(f"asset {asset_id!r} contains unknown metadata fields")
        version = entry.get("version")
        license_name = entry.get("license")
        notes = entry.get("notes", "")
        minimum = entry.get("min_app_version")
        if not safe_id(asset_id) or asset_id in seen_ids:
            fail(f"asset id is invalid or duplicated: {asset_id!r}")
        seen_ids.add(asset_id)
        if not isinstance(version, str) or not version.strip() or len(version.encode("utf-8")) > 128:
            fail(f"asset {asset_id}: version must be 1–128 characters")
        if not isinstance(license_name, str) or not license_name.strip() or len(license_name.encode("utf-8")) > 512:
            fail(f"asset {asset_id}: license is required")
        if not isinstance(notes, str) or len(notes.encode("utf-8")) > 8192:
            fail(f"asset {asset_id}: notes exceed 8192 characters")
        if semver_triplet(minimum) is None:
            fail(f"asset {asset_id}: min_app_version must be numeric x.y.z")
        if kind not in {"chimera_checkpoint", "pseudo_ai_knowledge_pack"}:
            fail(f"asset {asset_id}: unsupported kind {kind!r}")
        source, size, sha256 = read_asset(root / "assets", entry.get("file"))
        if size == 0:
            fail(f"asset {asset_id}: empty files are not supported")

        compatibility = {"min_app_version": minimum}
        extension = "keimkern" if kind == "chimera_checkpoint" else "json"
        if kind == "chimera_checkpoint":
            magic = entry.get("checkpoint_magic")
            if magic not in {"KEIMKRN2", "KEIMKRN3", "KEIMKRN4", "KEIMKRN5", "KEIMKRN6", "KEIMKRN7", "KEIMKRN8"}:
                fail(f"asset {asset_id}: unsupported checkpoint_magic")
            if size > MAX_CHECKPOINT_BYTES:
                fail(f"asset {asset_id}: checkpoint exceeds the GitHub Releases 2 GiB per-file cap")
            with source.open("rb") as checkpoint:
                if checkpoint.read(8) != magic.encode("ascii"):
                    fail(f"asset {asset_id}: checkpoint header does not match checkpoint_magic")
            compatibility["checkpoint_magic"] = magic
        else:
            if size > MAX_PACK_BYTES:
                fail(f"asset {asset_id}: knowledge pack exceeds 2 MiB")
            if entry.get("knowledge_pack_format", PACK_FORMAT) != PACK_FORMAT:
                fail(f"asset {asset_id}: unsupported knowledge_pack_format")
            validate_knowledge_pack(source, size)
            compatibility["knowledge_pack_format"] = PACK_FORMAT

        filename = f"{asset_id}-{safe_version(version)}.{extension}"
        if filename in seen_names:
            fail(f"asset filename collision: {filename}")
        seen_names.add(filename)
        shutil.copyfile(source, args.output_dir / filename)
        url = f"https://github.com/{args.repository}/releases/download/{quote(args.tag, safe='')}/{quote(filename, safe='')}"
        catalog_assets.append({
            "id": asset_id,
            "kind": kind,
            "version": version,
            "url": url,
            "sha256": sha256,
            "size_bytes": size,
            "license": license_name,
            "notes": notes,
            "compatibility": compatibility,
        })

    now = int(time.time())
    catalog = {
        "format": CATALOG_FORMAT,
        "version": 1,
        "channel": args.channel,
        "issued_at_unix": now,
        "expires_at_unix": now + MAX_CATALOG_LIFETIME,
        "assets": catalog_assets,
    }
    payload = json.dumps(catalog, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    payload_bytes = payload.encode("utf-8")
    if len(payload_bytes) > MAX_CATALOG_BYTES:
        fail("signed catalog payload exceeds the app's 1 MiB limit")
    message = DOMAIN + len(key_id.encode("utf-8")).to_bytes(4, "little") + key_id.encode("utf-8") + payload_bytes
    signed_json = json.dumps({
        "format": SIGNED_FORMAT,
        "key_id": key_id,
        "payload_json": payload,
        "signature_hex": sign(message).hex(),
    }, ensure_ascii=False, indent=2) + "\n"
    if len(signed_json.encode("utf-8")) > MAX_CATALOG_BYTES:
        fail("signed catalog envelope exceeds the app's 1 MiB limit")
    (args.output_dir / "update-catalog.json").write_text(signed_json, encoding="utf-8")
    print(f"Created signed OTA catalog with {len(catalog_assets)} curated asset(s); trust key {key_id} ({public_key.hex()[:12]}…).")


if __name__ == "__main__":
    main()
