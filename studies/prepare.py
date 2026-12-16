"""Recover the exact study splits from local, byte-identical sources."""

import argparse
import json
import os
from pathlib import Path

from studies.corpus import sha

SPLITS = ("train", "val", "test")


def code_files(roots: list[Path], records: list[dict]) -> dict[str, bytes]:
    sizes = {r["size"] for r in records}
    needed = {r["sha256"] for r in records}
    if len(needed) != len(records):
        raise ValueError("duplicate code file in manifest")
    found = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"invalid source directory {root}")
        for folder, dirs, files in os.walk(root):
            dirs[:] = [
                d for d in dirs if not d.startswith(".") and d != "site-packages"
            ]
            for name in files:
                path = Path(folder, name)
                if (
                    path.suffix not in (".py", ".c")
                    or path.is_symlink()
                    or not path.is_file()
                    or path.stat().st_size not in sizes
                ):
                    continue
                data = path.read_bytes()
                digest = sha(data)
                if digest in needed:
                    found[digest] = data
                    needed.remove(digest)
                    if not needed:
                        return found
    raise ValueError(f"{len(needed)} code files missing, first digest {min(needed)}")


def prepare(out: Path, text: Path | None, roots: list[Path]):
    manifest = Path(__file__).with_name("splits.json").read_bytes()
    meta = json.loads(manifest)
    streams = {}
    if text is not None:
        data = text.read_bytes()
        if sha(data) != meta["shakespeare"]:
            raise ValueError("Shakespeare source digest mismatch")
        start = 0
        for split in SPLITS:
            name = "text-" + split
            end = start + meta[name]["bytes"]
            streams[name] = data[start:end]
            start = end
        if start != len(data):
            raise ValueError("split sizes disagree with text length")
    if roots:
        found = code_files(roots, meta["files"])
        for split in SPLITS:
            streams["code-" + split] = b"".join(
                found[r["sha256"]] for r in meta["files"] if r["split"] == split
            )
    for name, payload in streams.items():
        if sha(payload) != meta[name]["sha256"] or len(payload) != meta[name]["bytes"]:
            raise ValueError(f"{name} does not match the manifest")
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in {**streams, "splits.json": manifest}.items():
        dest = out / name
        if dest.exists():
            if dest.read_bytes() != payload:
                raise ValueError(f"refusing to replace a different {name}")
        else:
            with dest.open("xb") as target:
                target.write(payload)
        print(name, len(payload), sha(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, help="unmodified raw Shakespeare bytes")
    parser.add_argument("--code-root", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.text or args.code_root):
        parser.error("supply --text, --code-root or both")
    prepare(args.out, args.text, args.code_root)


if __name__ == "__main__":
    main()
