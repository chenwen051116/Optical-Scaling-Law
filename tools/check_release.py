"""Check every file in the release checksum manifest using Python 3.11+."""
import argparse
import hashlib
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Also fail on unexpected files, apart from .git")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = root / "SHA256SUMS"
    errors = []
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, rel = line.split("  ", 1)
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or rel in names:
            raise ValueError(f"Invalid manifest path {rel}")
        names.add(rel)
        if not path.is_file():
            errors.append(f"Missing {rel}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                errors.append(f"Changed {rel}")
    if args.strict:
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if ".git" not in p.relative_to(root).parts and p.is_file()}
        errors.extend("Unexpected " + rel for rel in sorted(actual - names - {"SHA256SUMS"}))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"All {len(names)} listed files match SHA-256")

if __name__ == "__main__":
    main()
