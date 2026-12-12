"""Resume verified downloads of the two public native training files."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improvement"))
from download_native import RELEASE, REPO, ROOT, metadata


def fetch(url: str, path: Path, start: int, length: int) -> int:
    if path.is_file() and path.stat().st_size == length:
        return length
    progress = path.with_suffix(".part")
    received = progress.stat().st_size if progress.exists() else 0
    for attempt in range(7):
        if received == length:
            progress.replace(path)
            return length
        piece = path.with_suffix(".response")
        status = subprocess.run([
            "curl", "-sS", "--fail", "--location", "--connect-timeout", "12", "--max-time", "125",
            "--max-filesize", str(length - received), "--range", f"{start + received}-{start + length - 1}",
            "--write-out", "%{http_code}", "--output", str(piece), url,
        ], check=False, capture_output=True)
        if status.stdout == b"206" and piece.is_file() and piece.stat().st_size <= length - received:
            with piece.open("rb") as source, progress.open("ab") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            received = progress.stat().st_size
        piece.unlink(missing_ok=True)
        if received < length:
            time.sleep(min(attempt + 1, 5))
    if received == length:
        progress.replace(path)
        return length
    raise OSError(f"Incomplete byte range {start}–{start + length - 1}: {received}/{length}")


def download(name: str, workers: int) -> None:
    source = metadata((f"train_{name}",))[0]
    file = Path(source["path"]).name
    final = ROOT / file
    if final.is_file():
        return
    size = source["size"]
    url = f'{REPO}/resolve/{RELEASE}/{source["path"]}?download=true'
    parts = ROOT / f"{name}-public-parts-v2"
    parts.mkdir(exist_ok=True)
    block_size = 96 * 1024**2
    jobs = [(parts / f"{position:012d}.ok", position, min(size - position, block_size))
            for position in range(0, size, block_size)]
    started = time.monotonic()
    saved, last = 0, 0
    print(f"{name} downloading {size/1e9:.2f} GB in public byte ranges", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(fetch, url, *job) for job in jobs]
        for task in as_completed(tasks):
            saved += task.result()
            if saved - last >= 1e9 or saved == size:
                elapsed = time.monotonic() - started
                print(f"{name} {saved/1e9:.2f}/{size/1e9:.2f} GB | {saved/elapsed/1e6:.1f} MB/s", flush=True)
                last = saved
    pending = final.with_suffix(".assemble-v2")
    digest = hashlib.sha256()
    with pending.open("wb") as destination:
        for piece, _, _ in jobs:
            with piece.open("rb") as origin:
                for chunk in iter(lambda: origin.read(4 * 1024**2), b""):
                    digest.update(chunk)
                    destination.write(chunk)
    if digest.hexdigest() != source["lfs"]["oid"] or pending.stat().st_size != size:
        raise OSError(f"SHA-256 or size mismatch for {file}")
    pending.replace(final)
    for piece, _, _ in jobs:
        piece.unlink()
    parts.rmdir()
    print(f"{name} verified SHA-256 {digest.hexdigest()} in {time.monotonic() - started:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("ssp126", "ssp585"))
    parser.add_argument("--workers", type=int, default=26)
    args = parser.parse_args()
    download(args.scenario, args.workers)


if __name__ == "__main__":
    main()
