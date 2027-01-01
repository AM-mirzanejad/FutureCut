"""Scan a public GitHub repo or a zip archive without cloning.

`futurecut scan https://github.com/owner/repo` downloads the default-branch
archive from codeload.github.com into a temp dir and scans it. Nothing is
executed; the archive is only read. Extraction is defensive: absolute and
parent-traversing members are skipped, member count and total extracted
bytes are capped, and malformed archives yield no findings instead of
crashing.
"""
from __future__ import annotations

import io
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .findings import Finding
from .scanner import scan_path

GITHUB_RE = re.compile(
    r"^https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/tree/([\w./-]+))?/?$"
)
MAX_MEMBERS = 5000
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_MEMBER_BYTES = 8 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024


def is_remote(target: str) -> bool:
    return bool(GITHUB_RE.match(target)) or target.endswith(".zip")


def _safe_member(member: str) -> str | None:
    normalized = member.replace("\\", "/")
    if normalized.startswith("/") or ":" in normalized.split("/")[0]:
        return None
    parts = [p for p in normalized.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def _scan_zip_bytes(data: bytes, label: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return findings
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        total = 0
        with archive:
            for info in archive.infolist()[:MAX_MEMBERS]:
                member = _safe_member(info.filename)
                if member is None or not member.endswith((".py", ".ipynb")):
                    continue
                if info.file_size > MAX_MEMBER_BYTES:
                    continue
                total += info.file_size
                if total > MAX_TOTAL_BYTES:
                    break
                target = (root / member).resolve()
                if root not in target.parents:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.write_bytes(archive.read(info))
                except (zipfile.BadZipFile, RuntimeError, OSError):
                    continue
        for finding in scan_path(Path(tmp)):
            try:
                rel = Path(finding.path).relative_to(tmp)
            except ValueError:
                rel = Path(Path(finding.path).name)
            finding.path = label + "/" + str(rel)
            findings.append(finding)
    return findings


def scan_remote(target: str) -> list[Finding]:
    match = GITHUB_RE.match(target)
    if match:
        owner, repo, branch = match.groups()
        ref = branch or "HEAD"
        url = f"https://codeload.github.com/{owner}/{repo}/zip/{ref}"
        request = urllib.request.Request(
            url, headers={"User-Agent": "futurecut"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(MAX_DOWNLOAD_BYTES + 1)
        if len(data) > MAX_DOWNLOAD_BYTES:
            return []
        return _scan_zip_bytes(data, f"github.com/{owner}/{repo}")
    return _scan_zip_bytes(Path(target).read_bytes(), target)
