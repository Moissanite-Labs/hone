#!/usr/bin/env python3
"""Check that sealed byte prefixes of pre-registered files are unchanged.

docs/PREREGISTRATION.md section 7.2 says amendments are appended as dated addenda and the
original text is never overwritten. docs/SEALS.json records, for each seal, how many
leading bytes of the file it covers and their SHA-256. This script recomputes every
digest. Any edit inside a sealed prefix, however small, makes it fail.

Bytes after the last seal are reported as an unsealed tail. That is allowed (a new
addendum is unsealed until its entry is added) unless --strict is given.

Standard library only.
    python3 tools/verify_seal.py            # verify
    python3 tools/verify_seal.py --strict   # also fail on an unsealed tail
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def verify(root: Path, ledger_path: Path, strict: bool = False) -> Tuple[List[str], List[str]]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("schema") != "hone-seals-v1":
        return [], [f"{ledger_path}: unknown schema {ledger.get('schema')!r}"]
    lines: List[str] = []
    errors: List[str] = []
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
    args = ap.parse_args()
    lines, errors = verify(args.root, args.ledger or args.root / "docs" / "SEALS.json", strict=args.strict)
    print("\n".join(lines))
    for err in errors:
        print(f"ERROR {err}", file=sys.stderr)
    print(f"{'FAIL' if errors else 'PASS'}: {len(errors)} seal error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
