"""Fetch the six published image archives into an external cache and check their bytes."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

BASES = {
    "mnist": ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"],
    "fmnist": ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"],
    "kmnist": ["https://codh.rois.ac.jp/kmnist/dataset/kmnist/"],
}
HASHES = {
    "mnist": ["440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"],
    "fmnist": ["3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84", "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"],
    "kmnist": ["51467d22d8cc72929e2a028a0428f2086b092bb31cfb79c69cc0a90ce135fde4", "edd7a857845ad6bb1d0ba43fe7e794d164fe2dce499a1694695a792adfac43c5"],
}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def fetch(cache, name, sources, expected, offline):
    target = cache / name
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Digest mismatch in existing {target}. Move the file aside before retrying.")
    elif offline:
        raise FileNotFoundError(target)
    else:
        errors = []
        for url in sources:
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
                temp = Path(stream.name)
            try:
                with urlopen(Request(url, headers={"User-Agent": "optical-scaling-reproduction/1"}), timeout=90) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if digest(temp) != expected:
                    raise ValueError("Downloaded bytes failed SHA-256")
                temp.replace(target)
                break
            except (OSError, ValueError) as exc:
                errors.append(f"{url} {exc}")
            finally:
                temp.unlink(missing_ok=True)
        else:
            raise RuntimeError("\n".join(errors))
    print(f"{expected}  {name}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for dataset, bases in BASES.items():
        for split, upstream, expected in zip(("train", "test"), ("train", "t10k"), HASHES[dataset]):
            name = f"{dataset}_{split}_images.gz"
            fetch(args.cache, name, [base + upstream + "-images-idx3-ubyte.gz" for base in bases], expected, args.offline)

if __name__ == "__main__":
    main()
