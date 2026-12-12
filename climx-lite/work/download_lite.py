import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time

repo = "https://huggingface.co/datasets/isp-uv-es/ClimX"
api = "https://huggingface.co/api/datasets/isp-uv-es/ClimX"
data_path = Path("data/lite")
data_path.mkdir(parents=True, exist_ok=True)

def curl_json(url):
    return json.loads(subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "15", "--max-time", "35", url,
    ]))

started = time.perf_counter()
revision = "262ab0501be8808e909e768e489926356f6639e8"
file_entries = curl_json(f"{api}/tree/{revision}/lite")
assert len(file_entries) == 7 and all(
    entry["type"] == "file" and entry["path"].startswith("lite/")
    and entry["path"].endswith(".nc") for entry in file_entries
)

def fetch(entry):
    filename = Path(entry["path"]).name
    destination = data_path / filename
    temporary = destination.with_suffix(".nc.part")
    expected_size = entry["size"]
    expected_hash = entry.get("lfs", {}).get("oid")
    file_start = time.perf_counter()
    cached = destination.is_file() and destination.stat().st_size == expected_size
    if not cached:
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "2", "--retry-delay", "1", "--connect-timeout", "15",
            "--max-time", "300", "--output", str(temporary),
            f'{repo}/resolve/{revision}/{entry["path"]}?download=true',
        ], check=True)
    candidate = destination if cached else temporary
    assert candidate.stat().st_size == expected_size, entry["path"]
    with candidate.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert not expected_hash or expected_hash == digest, entry["path"]
    if not cached:
        candidate.replace(destination)
    elapsed = time.perf_counter() - file_start
    print(f"{elapsed:7.2f}s {expected_size:>10,d} {filename}", flush=True)
    return {"name": filename, "bytes": expected_size, "sha256": digest, "seconds": elapsed, "cached": cached}

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    completed = list(pool.map(fetch, file_entries))

elapsed = time.perf_counter() - started
timings = {"repository": repo, "revision": revision, "seconds": elapsed, "bytes": sum(file["bytes"] for file in completed), "files": completed}
Path("download-timing.json").write_text(json.dumps(timings, indent=2) + "\n")
print(f"Download and integrity checks: {elapsed:.2f}s; {timings['bytes']:,} bytes; {revision}", flush=True)
