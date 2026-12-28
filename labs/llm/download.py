"""ينزّل ملفي ويكيبيديا اللذين تدرّب عليهما الدورة (222 ميجابايت) من نسخة مثبتة، ويتحقق من بصمة كل ملف.

python -m labs.llm.download datasets/wikipedia
"""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/"
FILES = {
    "20231101.ar/train-00004-of-00007.parquet": "f035e9118745d465529d48b0b1893824a4f266af2474694dcd35823e767aad17",  # pragma: allowlist secret
    "20231101.simple/train-00000-of-00001.parquet": "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0",  # pragma: allowlist secret
}


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(folder, files=FILES, source=SOURCE):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        path = folder / name.replace("/", "-")
        if path.exists() and digest(path) == expected:
            print(f"ready {path.name}")
            continue
        print(f"downloading {path.name}")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(source + name, part)
        if digest(part) != expected:
            part.unlink()
            raise SystemExit(f"checksum mismatch: {path.name}. Run the command again.")
        os.replace(part, path)                           # الاسم النهائي لا يظهر إلا لملف سليم


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    download(parser.parse_args().folder)
