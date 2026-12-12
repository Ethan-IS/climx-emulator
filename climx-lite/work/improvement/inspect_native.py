from pathlib import Path
import sys
import time

import fsspec
import h5py

ROOT = "https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/262ab0501be8808e909e768e489926356f6639e8/full"
NAME = "NorESM2-MM_r1i1p1f1_with_forcing_"
VAR = ("time", "tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind")
suffix = sys.argv[1] if len(sys.argv) > 1 else "hist_train_1932_2014"
start = time.perf_counter()
url = f"{ROOT}/{NAME}{suffix}.nc?download=true"
with fsspec.open(url, "rb", block_size=262144, cache_type="bytes", client_kwargs={"trust_env": True}) as remote:
    print("File length:", remote.size, flush=True)
    with h5py.File(remote) as dataset:
        for name in VAR:
            if name not in dataset:
                continue
            array = dataset[name]
            print(name, array.shape, array.chunks, array.dtype, array.compression, flush=True)
            if array.chunks:
                relevant = [(0, 0, 0, 0), (0, min(11000, array.shape[1]-1), 0, 0),
                            (0, min(22000, array.shape[1]-1), 0, 0)]
                for coord in relevant:
                    chunk = array.id.get_chunk_info_by_coord(coord)
                    print("  ", chunk.chunk_offset, chunk.byte_offset, chunk.size, flush=True)
print(f"Metadata read in {time.perf_counter() - start:.2f}s", flush=True)
