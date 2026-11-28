# Reviewer archive release procedure

The version-specific reviewer archive is a separate release asset, not a file tracked in Git. Its current state is in [`release/reviewer_archive_status.json`](release/reviewer_archive_status.json). Public redistribution of the recorded archive was confirmed by an authorized author on 2026-11-29. No public download URL or release tag exists until the asset is uploaded and verified.

## Before a public release

1. Confirm that the archive filename and SHA-256 exactly match the author-confirmed record. If any byte changes, obtain permission for the new exact archive before publication; do not replace bytes at a cited URL.
2. Review the archive’s content and availability manifests. Remove any item whose rights or privacy status is unresolved and rebuild only if the analysis remains accurately supported.
3. Set `ARCHIVE` to the approved local ZIP path and run `python scripts/verify_reviewer_release.py --archive "$ARCHIVE"` before release. Confirm the expected filename, byte count, and SHA-256 in the status record.
4. Create a new versioned GitHub Release and upload that exact ZIP and its SHA-256 sidecar. Record the immutable tag, release commit, release page URL, and version-specific asset URL in `release/reviewer_archive_status.json` and the README. The moving `latest` URL may be used for navigation only; papers and response packages must use the version-specific asset URL.
5. Run the verifier with `--download` from an unauthenticated environment. It fetches the direct public asset URL and checks the downloaded byte count and SHA-256 against the release record. Do not publish a URL or claim a release if the fetch or hash check fails.
6. Regenerate the manuscript and response package with the verified versioned URL, then verify that the package filename, release tag, direct URL, byte count, and checksum all agree with the public asset. Preserve older releases and their package copies.

The archive supports output reanalysis only. A successful output analysis is not independent training reproduction. This release procedure must not launch training.
