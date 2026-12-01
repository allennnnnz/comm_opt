"""M24 frozen shape policy and baseline configuration matrix."""

from itertools import product
import random


WIDTHS = (5120, 8192)
TOKENS = (1, 2, 4, 8, 16, 32, 64)
SHAPES = tuple(product(WIDTHS, TOKENS))
CALIBRATION_SEEDS = (2401, 2402, 2403)
VALIDATION_SEEDS = tuple(range(2411, 2423))
SCHEDULE_SEED = 20261203
SYSTEM_NCCL = "/usr/lib/x86_64-linux-gnu/libnccl.so.2.32.6"
SYSTEM_NCCL_VERSION = 23206
ANCHORS = ("prototype", "vllm_default")
CORE = ("vllm_1stage", "vllm_2stage", "torch_nccl", "torch_symm_one", "torch_symm_two")
CTAS = (1, 2, 4, 8, 16, 32, 64)
TUNING_KEYS = ("NCCL_ALGO", "NCCL_PROTO", "NCCL_SYM_KERNEL", "NCCL_SYM_CTAS", "NCCL_WIN_ENABLE",
               "VLLM_CUSTOM_ALLREDUCE_ALGO")
KERNELS = {"agll": "AllReduce_AGxLL_R", "rsag": "AllReduce_RSxLD_AGxST"}


def configurations():
    """Map launch group to env and candidate names timed in that process."""
    matrix = {"core": {"env": {}, "impls": list(CORE)}}
    for algo, proto in (("auto", "auto"), *product(("Ring", "Tree"), ("LL", "LL128", "Simple"))):
        name = f"nccl_normal_{algo.lower()}_{proto.lower()}"
        forced = {} if algo == "auto" else {"NCCL_ALGO": algo, "NCCL_PROTO": proto}
        matrix[name] = {"env": forced, "impls": [name]}
    matrix["nccl_sym_auto"] = {"env": {"NCCL_WIN_ENABLE": "1"},
                               "impls": ["nccl_sym_auto", "nccl_sym_auto_copy"]}
    for kernel, ctas in product(KERNELS, CTAS):
        name = f"nccl_sym_{kernel}_c{ctas}"
        matrix[name] = {
            "env": {"NCCL_WIN_ENABLE": "1", "NCCL_SYM_KERNEL": KERNELS[kernel], "NCCL_SYM_CTAS": str(ctas)},
            "impls": [name],
        }
    return matrix


def cell_order(seed, cells):
    # One common GPU-verified warmup cell, then shuffle the paired matrix.
    entries = [tuple(cell) for cell in cells]
    random.Random(seed).shuffle(entries)
    return entries


def prototype_config(hidden, tokens):
    if (hidden, tokens) == (8192, 64):
        return "m24_h8192_rotated"
    return f"m24_h{hidden}_one"


def calibration_cells(group):
    return [(impl, hidden, nt) for impl in (*ANCHORS, *group["impls"]) for hidden, nt in SHAPES]


def validation_cells(group_name, winners):
    cells = set()
    for item in winners:
        if item["group"] != group_name:
            continue
        hidden, tokens = item["hidden"], item["tokens"]
        cells.update((impl, hidden, tokens) for impl in (*ANCHORS, item["impl"]))
    return sorted(cells)
