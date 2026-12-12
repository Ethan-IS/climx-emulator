"""Download the two pinned public ClimX files used by the native experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

RELEASE = "262ab0501be8808e909e768e489926356f6639e8"
REPO = "https://huggingface.co/datasets/isp-uv-es/ClimX"
API = "https://huggingface.co/api/datasets/isp-uv-es/ClimX"
MAIN_FILES = ("hist_train_1932_2014",)
PART_SIZE = 512 * 1024 * 1024
N_WORKERS = 9
ROOT = Path(__file__).resolve().parents[1] / "data/native"

def metadata(files: tuple[str, ...]) -> list[dict]:
    response = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", f"{API}/tree/{RELEASE}/full"])
    entries = json.loads(response)
    return [next(entry for entry in entries if entry["path"].endswith(f"_{suffix}.nc")) for suffix in files]

def download(entry: dict, pool: ThreadPoolExecutor) -> dict:
    started = time.perf_counter()
    size = entry["size"]
    expected_digest = entry["lfs"]["oid"]
    filename = Path(entry["path"]).name
    destination = ROOT / filename
    if destination.is_file():
        with destination.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == expected_digest:
                print(f"Verified cached {filename}", flush=True)
                return {"name": filename, "bytes": size, "seconds": time.perf_counter() - started, "cached": True}
        raise ValueError(f"Unexpected existing file at {destination}")
    temporary = destination.with_suffix(".nc.partial")
    url = f'{REPO}/resolve/{RELEASE}/{entry["path"]}?download=true'
    ranges = [(start, min(start + PART_SIZE, size) - 1) for start in range(0, size, PART_SIZE)]
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, size)

    def fetch(r: tuple[int, int]) -> int:
        start, end = r
        count = end - start + 1
        part = temporary.with_name(f"{temporary.name}.{start:012}")
        try:
            status = subprocess.check_output([
                "curl", "--silent", "--show-error", "--fail", "--location", "--retry", "3",
                "--max-time", "360", "--connect-timeout", "25", "--max-filesize", str(count),
                "--range", f"{start}-{end}", "--output", str(part), "--write-out", "%{http_code}", url,
            ])
            if status != b"206" or part.stat().st_size != count:
                raise ValueError(f"Unexpected response for {filename} bytes {start}-{end}")
            offset = start
            with part.open("rb") as handle:
                for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    view = memoryview(block)
                    while view:
                        written = os.pwrite(fd, view, offset)
                        view = view[written:]
                        offset += written
            return count
        finally:
            part.unlink(missing_ok=True)

    print(f"Downloading {filename} ({size:,} bytes)", flush=True)
    downloaded = 0
    try:
        for index, count in enumerate(pool.map(fetch, ranges), start=1):
            downloaded += count
            if index % 8 == 0 or downloaded == size:
                print(f"  {downloaded/1e9:.2f}/{size/1e9:.2f} GB | {time.perf_counter() - started:.1f}s", flush=True)
        assert downloaded == size
    finally:
        os.close(fd)
    with temporary.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    temporary.replace(destination)
    elapsed = time.perf_counter() - started
    print(f"Verified {filename} in {elapsed:.2f}s", flush=True)
    return {"name": filename, "bytes": size, "seconds": elapsed, "sha256": digest, "cached": False}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-validation", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    files = MAIN_FILES + (("train_ssp370",) if args.with_validation else ())
    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        results = [download(entry, executor) for entry in metadata(files)]
    (ROOT / "download-run.json").write_text(json.dumps({"revision": RELEASE, "files": results}, indent=2) + "\n")

if __name__ == "__main__":
    main()
