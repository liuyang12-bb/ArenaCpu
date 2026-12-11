"""Prepare the pinned public data locally. No GPU or training dependencies."""

import argparse
from hashlib import sha1, sha256, file_digest
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cpu_benchmark"
IMAGENETTE = ("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
              "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5")
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT = (f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{WIKI_REV}"
            "/wikitext-103-raw-v1/test-00000-of-00001.parquet",
            "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91")
ENCODING_FILES = tuple(("https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/" + name, digest)
                       for name, digest in (
    ("vocab.bpe", "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"),
    ("encoder.json", "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783")))


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def ensure_file(path, spec, download):
    url, expected = spec
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and download:
        if shutil.disk_usage(path.parent).free < 512 * 1024**2:
            raise OSError("At least 512 MiB free space is required during data preparation")
        staging = path.with_suffix(".download")
        with urlopen(Request(url, headers={"User-Agent": "ArenaCpu-Task2"}), timeout=120) as source, staging.open("wb") as out:
            shutil.copyfileobj(source, out)
        if digest(staging) != expected:
            raise ValueError(f"Downloaded bytes failed the SHA-256 check: {url}")
        staging.replace(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Use --download to fetch pinned inputs.")
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_images(data, archive):
    base = data / "wide_resnet"
    base.mkdir(parents=True, exist_ok=True)
    paths = []
    corpus_hash = sha256()
    # The verified archive is streamed. Only regular train JPEG members are extracted.
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            parts = name.parts
            if (not member.isfile() or len(parts) != 4 or parts[:2] != ("imagenette2-160", "train") or
                    name.suffix.lower() not in {".jpeg", ".jpg"} or any(p in {".", ".."} or "\\" in p or ":" in p for p in parts)):
                continue
            with tar.extractfile(member) as f:
                image = f.read()
            if not image.startswith(b"\xff\xd8\xff"):
                raise ValueError(f"Non-JPEG data in {name}")
            target = base.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_bytes() != image:
                target.write_bytes(image)
            paths.append(name.as_posix())
            corpus_hash.update(name.as_posix().encode() + b"\0" + sha256(image).digest())
    if len(paths) != 9469 or len(set(paths)) != len(paths):
        raise ValueError(f"Unexpected Imagenette train JPEG count: {len(paths)}")
    metadata = {"dataset": "Imagenette", "dataset_version": "imagenette2-160/train", "source_url": IMAGENETTE[0],
                "source_sha256": IMAGENETTE[1], "archive_bytes": archive.stat().st_size,
                "source_records": len(paths), "indexed_jpegs_sha256_in_archive_order": corpus_hash.hexdigest(),
                "jpeg_files": sorted(paths)}
    dump(base / "manifest.json", metadata)
    print(f"Imagenette: {len(paths)} real JPEGs", flush=True)


def prepare_text(data, parquet):
    import numpy as np
    import pyarrow.parquet as pq

    from .gpt.tokenizer import encoding

    base = data / "gpt"
    enc = encoding(base)
    offsets = []
    bpos, tpos = 0, 0
    rows = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    with (base / "text.utf8").open("wb") as raw, (base / "tokens.i32").open("wb") as tokens:
        for row in rows:
            text = row.strip()
            if not text:
                continue
            encoded = text.encode("utf-8")
            ids = enc.encode_ordinary(text) + [enc.eot_token]
            raw.write(encoded)
            tokens.write(np.asarray(ids, dtype="<i4").tobytes())
            offsets.append([bpos, len(encoded), tpos, len(ids)])
            bpos += len(encoded)
            tpos += len(ids)
    dump(base / "offsets.json", offsets)
    metadata = {"dataset": "WikiText-103", "dataset_version": "wikitext-103-raw-v1/test@" + WIKI_REV,
                "source_url": WIKITEXT[0], "source_sha256": WIKITEXT[1], "archive_bytes": parquet.stat().st_size,
                "source_records": len(rows), "nonempty_rows": len(offsets), "corpus_tokens_including_eot": tpos,
                "tokenizer": "tiktoken:gpt2", "encoding_files": [{"url": url, "sha256": sha} for url, sha in ENCODING_FILES],
                "prepared_sha256": {name: digest(base / name) for name in ("text.utf8", "tokens.i32", "offsets.json")}}
    dump(base / "manifest.json", metadata)
    print(f"WikiText: {len(offsets)}/{len(rows)} nonempty rows, {tpos} token IDs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned public sources")
    parser.add_argument("--encoding-only", action="store_true", help="Only verify/fetch GPT-2 vocab inputs")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    for spec in ENCODING_FILES:
        key = sha1(spec[0].encode(), usedforsecurity=False).hexdigest()
        ensure_file(data / "gpt" / ".tiktoken" / key, spec, args.download)
    if not args.encoding_only:
        archive = ensure_file(data / "raw" / "imagenette2-160.tgz", IMAGENETTE, args.download)
        parquet = ensure_file(data / "raw" / "wikitext103_test.parquet", WIKITEXT, args.download)
        prepare_images(data, archive)
        prepare_text(data, parquet)


if __name__ == "__main__":
    main()
