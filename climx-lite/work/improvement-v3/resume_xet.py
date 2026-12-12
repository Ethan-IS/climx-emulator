"""Resume official public ClimX inputs through Hugging Face's Xet range protocol."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

import lz4.frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improvement"))
from download_native import RELEASE, REPO, ROOT, metadata

BLOCK = 96 * 1024**2
WINDOW = 16 * 1024**2
RECONSTRUCTION_TIMEOUT = 25


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@dataclass(frozen=True)
class Payload:
    status: int
    fields: dict
    content: bytes


def payload(url: str, headers: dict, expected: int) -> Payload:
    with urlopen(Request(url, headers=headers), timeout=30) as path:
        values = dict(path.headers.items())
        if path.status != expected:
            raise OSError(f"Expected HTTP {expected}, got HTTP {path.status}")
        data = path.read()
        return Payload(path.status, values, data)


def from_json(url: str, headers: dict) -> dict:
    return json.loads(payload(url, headers, 200).content)


def size_and_xet(scenario: str) -> tuple[dict,str]:
    info = metadata((f"train_{scenario}",))[0]
    if info.get("xetHash"):
        return info,info["xetHash"]
    uri = f'{REPO}/resolve/{RELEASE}/{info["path"]}?download=true'
    opener = build_opener(NoRedirect)
    try:
        response = opener.open(Request(uri,method="HEAD"),timeout=20)
    except HTTPError as error:
        if error.code != 302:
            raise
        response = error
    file_id=response.headers["X-Xet-Hash"]
    if not re.fullmatch("[a-f0-9]{64}",file_id):
        raise ValueError("No valid Xet identifier on the pinned public object")
    return info,file_id


def chunk_decoder(buffer: bytes, expected_chunks: int) -> list[bytes]:
    result=[]
    offset=0
    for _ in range(expected_chunks):
        header=buffer[offset:offset+8]
        if len(header)!=8 or header[0]!=0 or header[4] not in (0,1,2):
            raise ValueError("Invalid Xorb chunk header")
        size=int.from_bytes(header[1:4],"little")
        decoded=int.from_bytes(header[5:8],"little")
        data=buffer[offset+8:offset+8+size]
        if len(data)!=size:
            raise ValueError("Incomplete Xorb chunk")
        if header[4]:
            data=lz4.frame.decompress(data)
        if header[4]==2:
            inverse=bytearray(decoded)
            start=0
            for lane in range(4):
                count=(decoded+3-lane)//4
                inverse[lane::4]=data[start:start+count]
                start+=count
            data=bytes(inverse)
        if len(data)!=decoded:
            raise ValueError("Xorb decoded length differs from the chunk header")
        result.append(data)
        offset+=8+size
    if offset!=len(buffer):
        raise ValueError("Xorb byte range has trailing data")
    return result


def download_entry(key:str, entry:dict) -> dict:
    ranges=entry["ranges"]
    requested="bytes="+",".join(f"{r['bytes']['start']}-{r['bytes']['end']}" for r in ranges)
    response=payload(entry["url"],{"Range":requested},206)
    if len(ranges)==1:
        items=[response.content]
    else:
        content_type=next(v for n,v in response.fields.items() if n.lower()=="content-type")
        message=BytesParser(policy=policy.default).parsebytes(
            ("Content-Type: "+content_type+"\r\nMIME-Version: 1.0\r\n\r\n").encode()+response.content)
        items=[part.get_payload(decode=True) for part in message.iter_parts()]
    if len(items)!=len(ranges):
        raise ValueError("Unexpected number of Xorb parts")
    loaded={}
    for spec, content in zip(ranges,items):
        if len(content)!=spec["bytes"]["end"]-spec["bytes"]["start"]+1:
            raise ValueError("The Xorb range did not match its advertised length")
        first,last=spec["chunks"]["start"],spec["chunks"]["end"]
        for index,chunk in enumerate(chunk_decoder(content,last-first),start=first):
            loaded[key,index]=chunk
    return loaded


class XetReader:
    def __init__(self, file_id:str, xorb_workers:int):
        self.file_id=file_id
        self.token=None
        self.lock=Lock()
        self.pool=ThreadPoolExecutor(max_workers=xorb_workers)

    def grant(self) -> dict:
        with self.lock:
            if self.token is None or self.token["exp"]<time.time()+60:
                token_path="https://huggingface.co/api/datasets/isp-uv-es/ClimX/xet-read-token/"+RELEASE
                self.token=from_json(token_path,{})
            return self.token

    def read(self, start:int, length:int) -> bytes:
        grant=self.grant()
        auth={"Authorization":"Bearer "+grant["accessToken"],"Range":f"bytes={start}-{start+length-1}"}
        reconstruction=from_json(f"{grant['casUrl']}/v2/reconstructions/{self.file_id}",auth)
        requested=[self.pool.submit(download_entry,key,entry) for key,entries in reconstruction["xorbs"].items()
                   for entry in entries]
        chunks={}
        for item in as_completed(requested):
            chunks.update(item.result())
        material=bytearray()
        for term in reconstruction["terms"]:
            count=len(material)
            bounds=term["range"]
            for offset in range(bounds["start"],bounds["end"]):
                material.extend(chunks[term["hash"],offset])
            if len(material)-count!=term["unpacked_length"]:
                raise ValueError("Xet reconstruction term has an invalid length")
        first=reconstruction["offset_into_first_range"]
        result=bytes(material[first:first+length])
        if len(result)!=length:
            raise ValueError("Partial reconstruction did not fill the requested output")
        return result

    def close(self) -> None:
        self.pool.shutdown()


def blocks(folder: Path, start: int, length: int, source: XetReader, window: int = WINDOW) -> int:
    if length < 1:
        raise ValueError("The requested range lies outside the pinned public file")
    complete=folder/f"{start:012d}.ok"
    if complete.is_file():
        if complete.stat().st_size!=length:
            raise ValueError("Unexpected length of an earlier completed block")
        return 0
    pending=complete.with_suffix(".part")
    resumed=pending.stat().st_size if pending.exists() else 0
    position=resumed
    with pending.open("ab") as output:
        while position<length:
            take=min(window,length-position)
            for retry in range(6):
                try:
                    data=source.read(start+position,take)
                    break
                except (TimeoutError, URLError, OSError, ValueError, KeyError) as problem:
                    if retry==5:
                        raise RuntimeError(f"Xet range {start+position} failed: {type(problem).__name__}") from None
                    time.sleep(min(30,2**retry))
            output.write(data)
            output.flush()
            position+=take
    pending.replace(complete)
    return length-resumed


def assemble(info:dict, folder:Path) -> None:
    destination=ROOT/Path(info["path"]).name
    pending=destination.with_suffix(f".{os.getpid()}.assemble-v3")
    checksum=hashlib.sha256()
    with pending.open("wb") as writer:
        for offset in range(0,info["size"],BLOCK):
            expected=min(BLOCK,info["size"]-offset)
            part=folder/f"{offset:012d}.ok"
            if part.stat().st_size!=expected:
                raise ValueError("Incomplete source block before SHA-256 verification")
            with part.open("rb") as reader:
                for chunk in iter(lambda:reader.read(4*1024**2),b""):
                    checksum.update(chunk)
                    writer.write(chunk)
    if checksum.hexdigest()!=info["lfs"]["oid"] or pending.stat().st_size!=info["size"]:
        raise ValueError("Published SHA-256 does not match the reconstructed dataset")
    pending.replace(destination)
    print(destination.name, "published SHA-256 verified", checksum.hexdigest(),flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario",choices=("ssp126","ssp585"))
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--xorb-workers",type=int,default=48)
    parser.add_argument("--priority",type=int,nargs="*",default=[])
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    info, file_id=size_and_xet(args.scenario)
    folder=ROOT/f"{args.scenario}-public-parts-v2"
    reader=XetReader(file_id,args.xorb_workers)
    started=time.monotonic()
    try:
        if args.probe:
            start,take=49_000_000,3*1024**2
            data=reader.read(start,take)
            with (folder/"000000000000.ok").open("rb") as block:
                block.seek(start)
                if block.read(take)!=data:
                    raise ValueError("Secure range test differs from the existing official range")
            print("Verified byte-for-byte range",len(data),"in",round(time.monotonic()-started,2),"s",flush=True)
            return
        folder.mkdir(exist_ok=True)
        missing=[start for start in range(0,info["size"],BLOCK) if not (folder/f"{start:012d}.ok").is_file()]
        order={start:i for i,start in enumerate(args.priority)}
        missing.sort(key=lambda start:(order.get(start,len(order)),start))
        fetched=0
        for window in (WINDOW,4*1024**2):
            if not missing:
                break
            failed=[]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                tasks={pool.submit(blocks,folder,start,min(info["size"]-start,BLOCK),reader,window):start
                       for start in missing}
                for i,result in enumerate(as_completed(tasks),1):
                    try:
                        fetched+=result.result()
                    except (RuntimeError,OSError,ValueError) as problem:
                        failed.append(tasks[result])
                        print(f"{args.scenario} retry required for block {tasks[result]} ({type(problem).__name__})",flush=True)
                    if i%4==0 or i==len(tasks):
                        print(f"{args.scenario} {i}/{len(tasks)} blocks processed, "
                              f"{fetched/1e9:.2f} GB fetched in {time.monotonic()-started:.0f}s",flush=True)
            missing=failed
        if missing:
            raise RuntimeError(f"{len(missing)} official blocks are incomplete")
        assemble(info,folder)
    finally:
        reader.close()


if __name__=="__main__":
    main()
