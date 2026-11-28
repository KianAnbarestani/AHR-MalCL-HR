#!/usr/bin/env python3
"""Verify the reviewer archive and prevent stale or unapproved release links."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "KianAnbarestani/AHR-MalCL-HR"
STATUS = Path(__file__).resolve().parents[1] / "release" / "reviewer_archive_status.json"


def digest_stream(stream) -> tuple[int, str]:
    size = 0
    sha = hashlib.sha256()
    while True:
        block = stream.read(1024 * 1024)
        if not block:
            break
        size += len(block)
        sha.update(block)
    return size, sha.hexdigest()


def load_and_validate(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported status schema")
    art = data.get("artifact", {})
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.zip", art.get("filename", "")):
        raise ValueError("artifact filename is missing or unsafe")
    if not isinstance(art.get("bytes"), int) or art["bytes"] <= 0:
        raise ValueError("artifact byte count must be a positive integer")
    if not re.fullmatch(r"[0-9a-f]{64}", art.get("sha256", "")):
        raise ValueError("artifact SHA-256 must be lowercase hexadecimal")
    perm = data.get("permission", {})
    pub = data.get("publication", {})
    if pub.get("status") == "permission_blocked":
        if perm.get("status") != "author-confirmation" or perm.get("license_grant") is not None:
            raise ValueError("blocked status must reflect the unresolved permission record")
        if any(pub.get(k) is not None for k in ("tag", "commit", "release_url", "download_url")):
            raise ValueError("blocked archive must not contain publication URLs or identifiers")
    elif pub.get("status") == "authorized_not_published":
        if perm.get("status") != "cleared" or not perm.get("license_grant"):
            raise ValueError("authorized pending publication requires a recorded author permission")
        if any(pub.get(k) is not None for k in ("tag", "commit", "release_url", "download_url")):
            raise ValueError("unpublished archive must not contain publication URLs or identifiers")
    elif pub.get("status") == "published":
        if perm.get("status") != "cleared" or not perm.get("license_grant"):
            raise ValueError("published archive requires a documented permission grant")
        tag = pub.get("tag", "")
        commit = pub.get("commit", "")
        expected_release = f"https://github.com/{REPO}/releases/tag/{tag}"
        expected_download = f"https://github.com/{REPO}/releases/download/{tag}/{art['filename']}"
        if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
            raise ValueError("published archive requires a semantic version tag")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("published archive requires a full commit SHA")
        if pub.get("release_url") != expected_release or pub.get("download_url") != expected_download:
            raise ValueError("release URLs do not match the versioned tag and exact filename")
    else:
        raise ValueError("publication.status must be permission_blocked or published")
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path, help="local ZIP to verify")
    parser.add_argument("--status", type=Path, default=STATUS, help="release status JSON")
    parser.add_argument("--download", action="store_true", help="also fetch and hash an anonymous public asset")
    args = parser.parse_args()
    try:
        data = load_and_validate(args.status)
        art = data["artifact"]
        if args.archive.name != art["filename"]:
            raise ValueError(f"expected filename {art['filename']!r}, got {args.archive.name!r}")
        with args.archive.open("rb") as handle:
            size, sha = digest_stream(handle)
        if (size, sha) != (art["bytes"], art["sha256"]):
            raise ValueError(f"local archive mismatch: bytes={size}, sha256={sha}")
        print(f"local archive verified: {size} bytes; SHA-256 {sha}")
        pub = data["publication"]
        if pub["status"] in ("permission_blocked", "authorized_not_published"):
            if args.download:
                raise ValueError("cannot download an archive that has no public release URL")
            if pub["status"] == "permission_blocked":
                print("publication blocked: permission confirmation is still required; no public URL is recorded")
            else:
                print("permission confirmed; no public release exists yet; no public URL is recorded")
            return 0
        if args.download:
            request = urllib.request.Request(pub["download_url"], headers={"User-Agent": "AHR-MalCL-release-verifier/1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"anonymous download returned HTTP {response.status}")
                size, sha = digest_stream(response)
            if (size, sha) != (art["bytes"], art["sha256"]):
                raise ValueError(f"download mismatch: bytes={size}, sha256={sha}")
            print(f"anonymous public download verified: {size} bytes; SHA-256 {sha}")
        return 0
    except (OSError, ValueError, json.JSONDecodeError, urllib.error.URLError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
