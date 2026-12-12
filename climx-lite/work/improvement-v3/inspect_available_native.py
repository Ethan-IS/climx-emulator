"""Inspect which native HDF5 chunks are covered by the resumable public download."""
import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import sys

import h5py

from prepare_v3 import NATIVE, YEARS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improvement"))
from download_native import metadata

PART_BYTES = 96 * 1024**2


class CachedRanges(io.RawIOBase):
    def __init__(self, folder: Path, size: int, source=None, strict: bool = False) -> None:
        self.folder = folder
        self.size = size
        self.position = 0
        self.cache = {int(file.stem): file.stat().st_size for file in folder.glob("*.ok")}
        self.missing = set()
        self.source = source
        self.strict = strict
        self.shards = folder.parent / (folder.name + "-metadata")

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (0,self.position,self.size)[whence] + offset
        return self.position

    def tell(self) -> int:
        return self.position

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        view = memoryview(buffer).cast("B")
        limit = min(len(view), self.size-self.position)
        cursor = 0
        while cursor < limit:
            block = self.position // PART_BYTES * PART_BYTES
            offset = self.position - block
            count = min(PART_BYTES-offset,limit-cursor)
            path = self.folder / f"{block:012d}.ok"
            if path.is_file() and offset + count <= path.stat().st_size:
                with path.open("rb") as file:
                    contents = os.pread(file.fileno(),count,offset)
                view[cursor:cursor+count] = contents
            elif count <= 1024**2 and (self.source is not None or self.strict):
                slot_size=256*1024
                start=(self.position//slot_size)*slot_size
                end=min(start+slot_size,self.size)
                take=min(count,end-self.position)
                self.shards.mkdir(exist_ok=True)
                shard=self.shards/f"{start:012d}.bin"
                if not shard.exists():
                    if self.source is None:
                        raise OSError(f"Missing official source bytes at {self.position}")
                    content=self.source.read(start,end-start)
                    pending=shard.with_suffix(f".{os.getpid()}.partial")
                    pending.write_bytes(content)
                    pending.replace(shard)
                    self.missing.add(block)
                with shard.open("rb") as file:
                    contents=os.pread(file.fileno(),take,self.position-start)
                view[cursor:cursor+take]=contents
                count=take
            else:
                if self.strict:
                    raise OSError(f"Missing official source bytes at {self.position}")
                self.missing.add(block)
                view[cursor:cursor+count] = bytes(count)
            self.position += count
            cursor += count
        return limit


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario",choices=("ssp126","ssp585"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--augment-metadata",action="store_true")
    args=parser.parse_args()
    reader=None
    if args.augment_metadata:
        from resume_xet import XetReader, size_and_xet
        item,file_id=size_and_xet(args.scenario)
        reader=XetReader(file_id,12)
    else:
        item=metadata((f"train_{args.scenario}",))[0]
    ranges=CachedRanges(NATIVE/f"{args.scenario}-public-parts-v2",item["size"],reader)
    stats={}
    with h5py.File(ranges, "r") as file:
        for key in ("time","tas","tasmin","tasmax","pr","psl","huss","sfcWind"):
            ranges.missing.clear()
            ds=file[key]
            if ds.chunks is None:
                ds[:]
                stats[key]={"metadata_missing":sorted(ranges.missing)}
                continue
            needed=defaultdict(int)
            annual_covered=defaultdict(int)
            covered=[0]
            chunks=[0]
            def visit(part):
                chunks[0]+=1
                first=part.byte_offset//PART_BYTES*PART_BYTES
                stop=(part.byte_offset+part.size-1)//PART_BYTES*PART_BYTES+PART_BYTES
                lacking=[start for start in range(first,stop,PART_BYTES) if start not in ranges.cache]
                if not lacking:
                    covered[0]+=1
                    year=2015+part.chunk_offset[1]//365
                    annual_covered[year]+=1
                for start in lacking:
                    needed[start]+=1
            try:
                ds.id.chunk_iter(visit)
                error=None
            except Exception as e:
                error=str(e)
            stats[key]={"chunks_visited":chunks[0],"covered":covered[0],"missing_payload_parts":dict(needed),
                        "metadata_missing":sorted(ranges.missing),"covered_days_by_year":dict(annual_covered),"error":error}
            print(key,chunks[0],covered[0],len(needed),sorted(ranges.missing),error,flush=True)
    args.out.write_text(json.dumps(stats,indent=2)+"\n")
    if reader is not None:
        reader.close()


if __name__ == "__main__":
    main()
