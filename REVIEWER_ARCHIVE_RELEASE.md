# Reviewer archive release procedure

The version-specific reviewer archive is a separate release asset, not a file tracked in Git. Its current state is in [`release/reviewer_archive_status.json`](release/reviewer_archive_status.json). The recorded archive is permission-blocked; there is no public download URL or release tag.

## Before a public release

1. Obtain and retain the author/rights-holder confirmation that permits redistribution of the exact archive contents. Record the grant and date in the project’s approved rights record; do not infer permission from the code license.
2. Review the archive’s content and availability manifests. Exclude any item that is not cleared for redistribution and rebuild only if the contents must change. A byte change creates a new archive version; do not replace an existing release asset.
3. Set `ARCHIVE` to the approved local ZIP path and run `python scripts/verify_reviewer_release.py --archive "$ARCHIVE"` before release. Confirm the expected filename, byte count, and SHA-256 in the status record.
4. Create a new versioned GitHub Release and upload that exact ZIP. Record the immutable tag, release commit, release page URL, and version-specific asset URL in `release/reviewer_archive_status.json` and the README. The moving `latest` URL may be used for navigation only; papers and response packages must use the version-specific asset URL.
5. Run the verifier with `--download` from an unauthenticated environment. It fetches the direct public asset URL and checks the downloaded byte count and SHA-256 against the release record. Do not publish a URL or claim a release if the fetch or hash check fails.
6. Regenerate any manuscript/response package that names the released asset, then verify that package’s filename, release tag, direct URL, byte count, and checksum all agree with the public asset. Preserve older releases and their package copies.

The archive supports output reanalysis only. A successful output analysis is not independent training reproduction. This release procedure must not launch training.
