"""Dispatch policy shared by CPU tests, the worker and the build helper."""

from dataclasses import dataclass

MIN_TOKENS = 1
MAX_TOKENS = 64
CAPTURE_SIZES = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 63, 64)
# E04: one numerically aligned kernel per width; the route only selects the push rotation (D058), never the arithmetic.
ROUTES = ("h5120", "h8192", "h8192_rotated")


def pure_decode(scheduled, computed, prompt) -> bool:
    if not len(scheduled) or len(scheduled) != len(computed) or len(computed) != len(prompt):
        return False
    return all(n == 1 and c >= p for n, c, p in zip(scheduled, computed, prompt))


def select_kernel(hidden: int, effective: int, padded: int, decode: bool) -> str | None:
    if not (decode and MIN_TOKENS <= effective <= padded <= MAX_TOKENS):
        return None
    if hidden == 5120:
        return "h5120"
    if hidden == 8192:
        return "h8192_rotated" if effective == 64 else "h8192"
    return None


@dataclass(frozen=True)
class Step:
    effective: int
    padded: int
    decode: bool
    graph: str
    kernel: str | None
    dummy: bool


def choose_step(hidden, effective, padded, decode, graph, dummy=False) -> Step:
    kernel = select_kernel(hidden, effective, padded, decode)
    if graph != "NONE" and kernel != select_kernel(hidden, padded, padded, decode):
        raise RuntimeError(f"graph {padded} would select the wrong E04 kernel for {effective} tokens")
    return Step(effective, padded, decode, graph, kernel, dummy)
