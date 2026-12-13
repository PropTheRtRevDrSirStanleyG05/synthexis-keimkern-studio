# Release workflow

`.github/workflows/release.yml` builds and publishes the release
artifacts: Linux binary, `.deb`, AppImage, Windows `.exe`, Android APK
(debug-signed; no release keystore in CI), plus `SHA256SUMS.txt`.
The `.exe` is unsigned.

Trigger it either way:

- Push a version tag, e.g. `v0.2.0`, or
- GitHub → Actions → Release → Run workflow, with the tag input
  (default `v0.2.0`).

The release job creates/updates the GitHub release for that tag and
attaches every artifact. Seeded AI files, model sources, and
seeded-model licenses are held back from the release (project MIT
only); users seedify on their own machines/GPUs per
`docs/seedify-your-own.md`.

## Activation (one manual step)

The Muse GitHub App integration cannot write `.github/workflows/`
(GitHub returns 403 "Resource not accessible by integration" without
the workflows permission), so the workflow is staged in this repo at
`docs/ci/release.yml`. To activate: copy it to
`.github/workflows/release.yml` in the GitHub web UI (Add file →
Create new file), or grant the GitHub App the workflows permission
and re-push. Then trigger as above.
