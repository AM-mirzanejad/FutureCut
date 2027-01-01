"""Scan a public GitHub repo or a zip archive without cloning.

`futurecut scan https://github.com/owner/repo` downloads the default-branch
archive from codeload.github.com into a temp dir and scans it. Nothing is
executed; the archive is only read.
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


def is_remote(target: str) -> bool:
    return bool(GITHUB_RE.match(target)) or target.endswith(".zip")


def _scan_zip_bytes(data: bytes, label: str) -> list[Finding]:
    findings: list[Finding] = []
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.namelist():
                if member.endswith((".py", ".ipynb")) and ".." not in member:
                    target = Path(tmp) / member
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
        for finding in scan_path(Path(tmp)):
            finding.path = label + "/" + str(
                Path(finding.path).relative_to(tmp)
            )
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
            data = response.read()
        return _scan_zip_bytes(data, f"github.com/{owner}/{repo}")
    return _scan_zip_bytes(Path(target).read_bytes(), target)
