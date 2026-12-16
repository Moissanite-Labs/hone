#!/usr/bin/env python3
"""Check that sealed byte prefixes of pre-registered files are unchanged.

docs/PREREGISTRATION.md section 7.2 says amendments are appended as dated addenda and the
original text is never overwritten. docs/SEALS.json records, for each seal, how many
leading bytes of the file it covers and their SHA-256. This script recomputes every
digest. Any edit inside a sealed prefix, however small, makes it fail.

Bytes after the last seal are reported as an unsealed tail. That is allowed (a new
addendum is unsealed until its entry is added) unless --strict is given.

When --base-ref <git-ref> is passed (as CI does on every PR and push):
  - If <git-ref> already contains the ledger, the proposed files are verified against
    the trusted ledger at <git-ref> AND the proposed ledger must be strictly append-only
    relative to that trusted ledger (so editing sealed text and its digest together fails).
  - If <git-ref> does not yet contain the ledger (the initial ledger PR), every historical
    version of each sealed file committed on <git-ref> must be preserved byte-for-byte as
    a prefix and anchored by a matching entry in the proposed ledger, and any
    "commit <rev>" entry is checked directly against git history.

Standard library only.
    python3 tools/verify_seal.py                                  # verify
    python3 tools/verify_seal.py --strict                         # fail on unsealed tail
    python3 tools/verify_seal.py --strict --base-ref origin/main  # verify against trusted base
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
_COMMIT_REF_RE = re.compile(r"^commit\s+([0-9a-fA-F]{7,40})$")


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=False,
    )


def _git_blob(root: Path, rev: str, rel: str) -> Optional[bytes]:
    proc = _git(root, "show", f"{rev}:{rel}")
    return proc.stdout if proc.returncode == 0 else None


def _git_is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return _git(root, "merge-base", "--is-ancestor", ancestor, descendant).returncode == 0


def check_file(path: Path, seals: List[dict]) -> Tuple[List[str], List[str]]:
    """Return (report lines, error lines) for one sealed file."""
    lines: List[str] = []
    errors: List[str] = []
    if not path.is_file():
        return lines, [f"{path}: sealed file is missing"]
    data = path.read_bytes()
    previous = 0
    for seal in seals:
        label, n, want = seal["label"], int(seal["bytes"]), seal["sha256"].lower()
        if n <= previous:
            errors.append(f"{path.name}: seal '{label}' covers {n} bytes, not more than the seal before it ({previous})")
            continue
        previous = n
        if n > len(data):
            errors.append(f"{path.name}: seal '{label}' covers {n} bytes but the file has {len(data)}")
            continue
        got = hashlib.sha256(data[:n]).hexdigest()
        if got == want:
            lines.append(f"ok    {path.name}: '{label}' ({n} bytes) sha256 {got}")
        else:
            errors.append(f"{path.name}: seal '{label}' BROKEN: first {n} bytes hash to {got}, sealed as {want}")
    tail = len(data) - previous
    if tail > 0:
        lines.append(
            f"tail  {path.name}: {tail} bytes after the last seal; whole file sha256 {hashlib.sha256(data).hexdigest()}"
        )
    return lines, errors


def _verify_commit_anchors(
    root: Path,
    rel: str,
    seals: List[dict],
    base_ref: str,
    base_file_len: Optional[int],
) -> Tuple[List[str], List[str]]:
    lines: List[str] = []
    errors: List[str] = []
    for seal in seals:
        sealed_in = str(seal.get("sealed_in", ""))
        m = _COMMIT_REF_RE.match(sealed_in.strip())
        if not m:
            continue
        rev = m.group(1)
        resolved = _git(root, "rev-parse", "--verify", f"{rev}^{{commit}}")
        if resolved.returncode != 0:
            errors.append(f"{rel}: seal '{seal['label']}' names unknown commit {rev!r}")
            continue
        n = int(seal["bytes"])
        want = seal["sha256"].lower()
        if base_file_len is not None and n <= base_file_len:
            if not _git_is_ancestor(root, rev, base_ref):
                errors.append(
                    f"{rel}: seal '{seal['label']}' commit {rev} is not an ancestor of trusted base {base_ref}"
                )
                continue
        elif not _git_is_ancestor(root, rev, "HEAD"):
            errors.append(f"{rel}: seal '{seal['label']}' commit {rev} is not an ancestor of HEAD")
            continue
        hist_data = _git_blob(root, rev, rel)
        if hist_data is None:
            errors.append(f"{rel}: file does not exist at referenced commit {rev}")
            continue
        hist_sha = hashlib.sha256(hist_data).hexdigest()
        if len(hist_data) != n or hist_sha != want:
            errors.append(
                f"{rel}: seal '{seal['label']}' ({n} bytes, {want}) does not match commit {rev} "
                f"({len(hist_data)} bytes, {hist_sha})"
            )
            continue
        lines.append(f"anchor {Path(rel).name}: '{seal['label']}' matches commit {rev} ({n} bytes)")
    return lines, errors


def _verify_against_base(
    root: Path,
    ledger_path: Path,
    proposed_ledger: dict,
    base_ref: str,
) -> Tuple[List[str], List[str]]:
    lines: List[str] = []
    errors: List[str] = []
    if _git(root, "rev-parse", "--verify", f"{base_ref}^{{commit}}").returncode != 0:
        return [], [f"trusted base ref {base_ref!r} could not be resolved as a git commit"]

    try:
        ledger_rel = ledger_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return [], [f"{ledger_path}: ledger must reside inside root {root} when using --base-ref"]

    base_ledger_bytes = _git_blob(root, base_ref, ledger_rel)
    if base_ledger_bytes is not None:
        base_ledger = json.loads(base_ledger_bytes.decode("utf-8"))
        if base_ledger.get("schema") != "hone-seals-v1":
            return [], [f"{base_ref}:{ledger_rel}: unknown schema {base_ledger.get('schema')!r}"]
        lines.append(f"base  {ledger_rel}: enforcing trusted base ledger from {base_ref}")
        for rel, base_seals in base_ledger["files"].items():
            base_lines, base_errors = check_file(root / rel, base_seals)
            lines += [f"base  {ln}" for ln in base_lines]
            errors += [f"trusted base ({base_ref}): {err}" for err in base_errors]
            if rel not in proposed_ledger["files"]:
                errors.append(f"{ledger_rel}: proposed ledger removed sealed file {rel!r} present in {base_ref}")
                continue
            prop_seals = proposed_ledger["files"][rel]
            if len(prop_seals) < len(base_seals) or prop_seals[: len(base_seals)] != base_seals:
                errors.append(
                    f"{ledger_rel}: seals for {rel!r} are not append-only relative to trusted base {base_ref}"
                )
        for rel, prop_seals in proposed_ledger["files"].items():
            base_blob = _git_blob(root, base_ref, rel)
            a_lines, a_errors = _verify_commit_anchors(
                root, rel, prop_seals, base_ref, len(base_blob) if base_blob is not None else None
            )
            lines += a_lines
            errors += a_errors
        return lines, errors

    # Initial ledger (no ledger at base_ref yet): anchor every sealed file to all registered
    # historical revisions committed on base_ref plus base_ref itself.
    lines.append(f"base  {ledger_rel}: no ledger at {base_ref}; anchoring initial ledger to historical revisions")
    for rel, prop_seals in proposed_ledger["files"].items():
        path = root / rel
        if not path.is_file():
            errors.append(f"{path}: sealed file is missing")
            continue
        cur_data = path.read_bytes()
        prop_pairs = {(int(s["bytes"]), s["sha256"].lower()) for s in prop_seals}

        rev_proc = _git(root, "rev-list", "--reverse", base_ref, "--", rel)
        if rev_proc.returncode != 0:
            errors.append(f"{rel}: failed to inspect git history at {base_ref}")
            continue
        hist_revs = [ln.strip() for ln in rev_proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        base_blob = _git_blob(root, base_ref, rel)
        seen_versions = set()
        for rev in hist_revs:
            hist_data = _git_blob(root, rev, rel)
            if hist_data is None:
                continue
            hist_len = len(hist_data)
            hist_sha = hashlib.sha256(hist_data).hexdigest()
            if (hist_len, hist_sha) in seen_versions:
                continue
            seen_versions.add((hist_len, hist_sha))
            short = rev[:7]
            if len(cur_data) < hist_len or cur_data[:hist_len] != hist_data:
                errors.append(
                    f"{rel}: working tree modified historical version from commit {short} "
                    f"({hist_len} bytes, sha256 {hist_sha})"
                )
            elif (hist_len, hist_sha) not in prop_pairs:
                errors.append(
                    f"{ledger_rel}: initial ledger for {rel!r} is missing anchor seal for historical "
                    f"commit {short} ({hist_len} bytes, sha256 {hist_sha})"
                )
            else:
                lines.append(f"anchor {Path(rel).name}: historical commit {short} ({hist_len} bytes) sha256 {hist_sha}")

        if base_blob is not None:
            base_len = len(base_blob)
            base_sha = hashlib.sha256(base_blob).hexdigest()
            if (base_len, base_sha) not in seen_versions:
                if len(cur_data) < base_len or cur_data[:base_len] != base_blob:
                    errors.append(
                        f"{rel}: working tree modified base version at {base_ref} ({base_len} bytes, sha256 {base_sha})"
                    )
                elif (base_len, base_sha) not in prop_pairs:
                    errors.append(
                        f"{ledger_rel}: initial ledger for {rel!r} is missing anchor seal for {base_ref} "
                        f"({base_len} bytes, sha256 {base_sha})"
                    )
                else:
                    lines.append(f"anchor {Path(rel).name}: base {base_ref} ({base_len} bytes) sha256 {base_sha}")

        a_lines, a_errors = _verify_commit_anchors(
            root, rel, prop_seals, base_ref, len(base_blob) if base_blob is not None else None
        )
        lines += a_lines
        errors += a_errors
    return lines, errors


def verify(
    root: Path,
    ledger_path: Path,
    strict: bool = False,
    base_ref: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("schema") != "hone-seals-v1":
        return [], [f"{ledger_path}: unknown schema {ledger.get('schema')!r}"]
    lines: List[str] = []
    errors: List[str] = []
    if base_ref is not None:
        base_lines, base_errors = _verify_against_base(root, ledger_path, ledger, base_ref)
        lines += base_lines
        errors += base_errors
    for rel, seals in ledger["files"].items():
        got_lines, got_errors = check_file(root / rel, seals)
        lines += got_lines
        errors += got_errors
        if strict:
            errors += [f"unsealed tail (--strict): {ln}" for ln in got_lines if ln.startswith("tail ")]
    return lines, errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--ledger", type=Path, default=None, help="default: <root>/docs/SEALS.json")
    ap.add_argument("--strict", action="store_true", help="fail if any file has bytes after its last seal")
    ap.add_argument(
        "--base-ref",
        type=str,
        default=None,
        help="trusted git base revision (enforce append-only ledger from base, or anchor initial ledger to history)",
    )
    args = ap.parse_args()
    lines, errors = verify(
        args.root,
        args.ledger or args.root / "docs" / "SEALS.json",
        strict=args.strict,
        base_ref=args.base_ref,
    )
    if lines:
        print("\n".join(lines))
    for err in errors:
        print(f"ERROR {err}", file=sys.stderr)
    print(f"{'FAIL' if errors else 'PASS'}: {len(errors)} seal error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
