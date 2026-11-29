# Reviewer archive publication record and release procedure

The reviewer archive is a separate release asset, not a file tracked in Git. Public redistribution of this exact archive was confirmed by an authorized author on 2026-11-29. The public asset was downloaded anonymously and its size and SHA-256 were verified against the author-confirmed archive.

| Field | Published value |
|---|---|
| Tag | `v1.0.0` |
| Tagged commit | `fd60af1f71b12ba8d6aa88fd3a5260411b4a11ca` |
| Release page | https://github.com/KianAnbarestani/AHR-MalCL-HR/releases/tag/v1.0.0 |
| Direct ZIP | https://github.com/KianAnbarestani/AHR-MalCL-HR/releases/download/v1.0.0/Access-2026-48966_Reviewer_Reproducibility.zip |
| SHA-256 sidecar | https://github.com/KianAnbarestani/AHR-MalCL-HR/releases/download/v1.0.0/Access-2026-48966_Reviewer_Reproducibility.zip.sha256 |
| ZIP size | 22,377,699 bytes |
| ZIP SHA-256 | `898c2fbe830ecad5a676a6710d3b2212674913d35eb21d35f58d4fff6c8bea34` |

## Future version-specific releases

1. Confirm that the archive filename and SHA-256 exactly match the author-confirmed record. If any byte changes, obtain permission for that exact new archive; do not replace bytes at a cited URL.
2. Review the archive’s content and availability manifests. Remove any item whose rights or privacy status is unresolved and rebuild only if the analysis remains accurately supported.
3. Set `ARCHIVE` to the approved local ZIP path and run `python scripts/verify_reviewer_release.py --archive "$ARCHIVE"` before release. Confirm the expected filename, byte count, and SHA-256 in the status record.
4. Create a new versioned GitHub Release and upload that exact ZIP and its SHA-256 sidecar. Record the immutable tag, release commit, release page URL, and version-specific asset URL in `release/reviewer_archive_status.json` and the README. The moving `latest` URL may be used for navigation only; papers and response packages must use the version-specific asset URL.
5. Run the verifier with `--download` from an unauthenticated environment. It fetches the direct public asset URL and checks the downloaded byte count and SHA-256 against the release record. Do not publish a URL or claim a release if the fetch or hash check fails.
6. Regenerate the manuscript and response package with the verified versioned URL, then verify that the package filename, release tag, direct URL, byte count, and checksum all agree with the public asset. Preserve older releases and their package copies.

The ZIP contains revised 100-run evidence for reanalysis from preserved outputs. Independent retraining is outside its scope. The [Google Drive checkpoint folder](https://drive.google.com/drive/folders/1nNOvNkuX99_gDvieM0lkKN34hvS_OJdW) separately provides the 100 final Task 11 checkpoints and a checksum manifest.
