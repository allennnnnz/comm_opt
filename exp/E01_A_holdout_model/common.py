"""Shared helpers for E01 (model definition is fixed by S12; do not change after seeing test data)."""
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "E01_A_holdout_model"


def latest_dir():
    dirs = sorted(p for p in OUT.iterdir() if p.is_dir() and (p / "cells.csv").exists())
    return dirs[-1]


def load_cells(path, hidden=None):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            h = int(r["hidden"])
            if hidden is not None and h != hidden:
                continue
            r["hidden"], r["tokens"] = h, int(r["tokens"])
            r["stagger"], r["step"] = int(r["stagger"]), int(r["step"])
            r["median_us"] = float(r["median_us"])
            r["n_launches"] = int(r["n_launches"])
            r["per_launch"] = [float(x) for x in r["per_launch_us"].split(";")]
            rows.append(r)
    return rows


def features(r):
    H, T = r["hidden"], r["tokens"]
    U = H * 2 / 16
    rr = math.ceil(T / 8)
    W = rr * H * 2
    S = T * H * 2
    p = math.ceil(U / r["step"])
    s = r["stagger"]
    return dict(U=U, r=rr, W=W, S=S, p=p, s=s)


def mech_row(r):
    f = features(r)
    return [1.0, f["p"], f["W"], (1 - f["s"]) * f["W"] * f["r"]]


def predict_mech(coef, r):
    return float(np.dot(coef, mech_row(r)))


def predict_size(coefs, r):
    a, b = coefs[r["family"]]
    return a + b * features(r)["S"]
