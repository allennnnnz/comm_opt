"""Stage the two pinned public M25 checkpoints with a disk reserve."""

import argparse
import hashlib
from http.client import IncompleteRead
import json
import re
import shutil
import time
from pathlib import Path
from urllib.request import Request, urlopen

from huggingface_hub import HfApi, hf_hub_url

MIB = 1024**2
RESERVE = 25 * 1024**3
MODEL_REVISIONS = {
    "32B": ("5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c", 19328993904),
    "72B": ("698703eae6604af048a3d2f509995dc302088217", 41595756104),
}
METADATA_FILES = {
    "config.json", "generation_config.json", "merges.txt",
    "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
}
SHARD_PATTERN = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")


def model_manifest(label):
    model = f"Qwen/Qwen2.5-{label}-Instruct-AWQ"
    revision, weight_bytes = MODEL_REVISIONS[label]
    info = HfApi().model_info(model, revision=revision, files_metadata=True, token=False)
    if info.sha != revision or info.private or info.gated:
        raise RuntimeError(f"{model} pinned public metadata did not match")
    files = {}
    for entry in info.siblings:
        name = entry.rfilename
        shard = bool(SHARD_PATTERN.fullmatch(name))
        if name not in METADATA_FILES and not shard:
            continue
        checksum = entry.lfs.sha256 if shard and entry.lfs else entry.blob_id
        if not isinstance(entry.size, int) or entry.size <= 0 or not checksum:
            raise RuntimeError(f"{model} missing metadata for {name}")
        files[name] = dict(size=entry.size, checksum=checksum, shard=shard)
    if not METADATA_FILES <= files.keys():
        raise RuntimeError(f"{model} missing required config or tokenizer files")
    if sum(v["size"] for v in files.values() if v["shard"]) != weight_bytes:
        raise RuntimeError(f"{model} safetensors byte count did not match")
    return dict(repo_id=model, revision=revision, files=files)


def put_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def open_range(url, start, stop, size):
    request = Request(url, headers={"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"})
    response = urlopen(request, timeout=30)
    if response.status == 206 and response.headers.get("Content-Range") == f"bytes {start}-{stop - 1}/{size}":
        return response
    if response.status == 200 and start == 0 and stop == size:
        return response
    response.close()
    raise RuntimeError("unexpected HTTP range response")


def write_range(partial, url, stop, size, max_rate):
    start = partial.stat().st_size if partial.exists() else 0
    if start >= stop:
        return 0
    clock = time.monotonic()
    with open_range(url, start, stop, size) as response, partial.open("ab") as output:
        cursor = start
        while cursor < stop:
            count = min(MIB, stop - cursor)
            if shutil.disk_usage(partial.parent).free < RESERVE + count:
                raise RuntimeError("25 GiB disk reserve would be crossed")
            piece = response.read(count)
            if not piece:
                raise OSError("short HTTP response")
            output.write(piece)
            cursor += len(piece)
            if max_rate:
                delay = (cursor - start) / max_rate - (time.monotonic() - clock)
                if delay > 0:
                    time.sleep(delay)
    return stop - start


def stage_file(directory, manifest, name, limit, max_rate):
    entry = manifest["files"][name]
    target = directory / name
    partial = target.with_suffix(target.suffix + ".partial")
    size = entry["size"]
    if target.exists():
        if target.stat().st_size != size:
            raise RuntimeError(f"size of staged file does not match: {target}")
        return
    url = hf_hub_url(manifest["repo_id"], filename=name, revision=manifest["revision"])
    have = partial.stat().st_size if partial.exists() else 0
    stop = size if limit is None else min(size, have + limit)
    if have > size or shutil.disk_usage(directory).free < RESERVE + stop - have:
        raise RuntimeError(f"unexpected partial size or insufficient disk space for {name}")
    clock = time.monotonic()
    for end in range(min(have + 64 * MIB, stop), stop + 1, 64 * MIB):
        fetch_with_retry(partial, url, end, size, max_rate, name)
    if not partial.exists() or partial.stat().st_size < stop:
        fetch_with_retry(partial, url, stop, size, max_rate, name)
    elapsed = max(time.monotonic() - clock, 0.001)
    print(f"{manifest['repo_id']} {name}: {stop - have} bytes in {elapsed:.2f}s "
          f"({(stop - have) / MIB / elapsed:.2f} MiB/s)", flush=True)
    if stop != size:
        return
    with partial.open("rb") as stream:
        if entry["shard"]:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            header = f"blob {size}\0".encode()
            digest = hashlib.sha1(header + stream.read(), usedforsecurity=False).hexdigest()
    if digest != entry["checksum"]:
        raise RuntimeError(f"checksum failed for {name}; retained {partial}")
    partial.replace(target)


def fetch_with_retry(partial, url, stop, size, max_rate, name):
    for attempt in range(3):
        try:
            write_range(partial, url, stop, size, max_rate)
            return
        except (OSError, IncompleteRead, RuntimeError) as exc:
            # Exception messages may contain signed storage URLs.
            if isinstance(exc, RuntimeError) or attempt == 2:
                raise RuntimeError(f"{name} transfer failed ({type(exc).__name__})") from None
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/commopt-m25-models"))
    parser.add_argument("--model", choices=MODEL_REVISIONS)
    parser.add_argument("--probe-mib", type=int)
    parser.add_argument("--max-rate-mib", type=int, default=0)
    args = parser.parse_args()
    if args.probe_mib is not None and not (args.model and 1 <= args.probe_mib <= 64):
        parser.error("--probe-mib requires --model and accepts 1 through 64")
    if args.max_rate_mib < 0:
        parser.error("--max-rate-mib must be nonnegative")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".lock").open("a") as lock:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for label in ((args.model,) if args.model else MODEL_REVISIONS):
            manifest = model_manifest(label)
            directory = args.root / manifest["repo_id"].split("/")[-1]
            directory.mkdir(exist_ok=True)
            put_json(directory / "commopt_model_manifest.json", manifest)
            if args.probe_mib:
                shard = min(name for name, entry in manifest["files"].items() if entry["shard"])
                stage_file(directory, manifest, shard, args.probe_mib * MIB, args.max_rate_mib * MIB)
                continue
            # Place the model index and configs first. Shards are atomically promoted after hashing.
            for name in sorted(manifest["files"], key=lambda name: (manifest["files"][name]["shard"], name)):
                stage_file(directory, manifest, name, None, args.max_rate_mib * MIB)
            put_json(directory / "commopt_model_ready.json",
                     dict(repo_id=manifest["repo_id"], revision=manifest["revision"]))


if __name__ == "__main__":
    main()
