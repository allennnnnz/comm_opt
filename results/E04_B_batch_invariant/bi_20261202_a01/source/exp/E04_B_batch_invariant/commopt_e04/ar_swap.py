"""Swap vLLM's custom all-reduce ops for the E04 builds (S17 section 3.2).

COMMOPT_E04_AR = fixed (default: e04_ar_fixed, 6b013f57 absolute rank order = "BI original") | stock (e04_ar_stock) | wheel (no swap).
install() must run in every worker process before vLLM builds its CustomAllreduce (done in E04Worker.init_device).
Only the 10 python wrappers of vllm._custom_ops (R16a: _custom_ops.py:3271-3400) that CustomAllreduce uses are replaced; the
CustomAllreduce class itself (buffers, capture, register_graph_buffers, should_custom_ar) is untouched.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

OPS = ("init_custom_ar", "all_reduce", "dispose", "meta_size", "register_buffer", "get_graph_buffer_ipc_meta",
       "register_graph_buffers", "allocate_shared_buffer_and_handle", "open_mem_handle", "free_shared_buffer")
DEFAULT_BUILD = Path(__file__).resolve().parent.parent / "build"
_loaded = {}


def build_dir():
    return Path(os.environ.get("COMMOPT_E04_BUILD_DIR", DEFAULT_BUILD))


def filesha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name, build=None):
    """Import a built extension after checking its sha256 against build/manifest.json."""
    build = Path(build) if build else build_dir()
    key = (str(build), name)
    if key not in _loaded:
        manifest = json.loads((build / "manifest.json").read_text())
        if manifest.get("implementation") != "e04_bi_fused_v1":
            raise RuntimeError("unexpected E04 build revision")
        info = manifest["libraries"][name]
        path = build / info["path"]
        if filesha(path) != info["sha256"]:
            raise RuntimeError(f"E04 extension checksum mismatch: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _loaded[key] = module
    return _loaded[key]


def mode():
    value = os.environ.get("COMMOPT_E04_AR", "fixed")
    if value not in ("fixed", "stock", "wheel"):
        raise ValueError(f"COMMOPT_E04_AR must be fixed|stock|wheel, got {value}")
    return value


def install(build=None):
    m = mode()
    from vllm import _custom_ops as ops
    if m != "wheel":
        load(f"e04_ar_{m}", build)
        namespace = getattr(torch.ops, f"e04_ar_{m}")
        for name in OPS:
            setattr(ops, name, getattr(namespace, name))
    ops._e04_ar_mode = m
    return m
