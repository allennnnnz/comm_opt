"""E01 fit: fit the two S12 models using ONLY hidden=5120 rows; write model.json. Does not read H=8192 rows."""
import json
import sys
from statistics import median

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import features, latest_dir, load_cells, mech_row, predict_mech, predict_size


def main():
    d = latest_dir() if len(sys.argv) < 2 else __import__("pathlib").Path(sys.argv[1])
    train = load_cells(d / "cells.csv", hidden=5120)
    assert all(r["hidden"] == 5120 for r in train)
    y = np.array([r["median_us"] for r in train])
    X = np.array([mech_row(r) for r in train])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rank = int(np.linalg.matrix_rank(X))
    err = [abs(predict_mech(coef, r) - r["median_us"]) / r["median_us"] for r in train]
    out = {"cells_csv": str(d / "cells.csv"), "n_train": len(train), "train_hidden": 5120,
           "mechanism": {"form": "T = c0 + c1*p + c2*W + c3*(1-s)*W*r", "coef": coef.tolist(), "matrix_rank": rank,
                         "train_rel_err_median": median(err), "train_rel_err_max": max(err)},
           "size_only": {}}
    allerr = []
    for fam in ("v0", "two", "one"):
        rows = [r for r in train if r["family"] == fam]
        S = np.array([features(r)["S"] for r in rows])
        t = np.array([r["median_us"] for r in rows])
        A = np.stack([np.ones_like(S), S], 1)
        (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
        e = [abs(a + b * s - tt) / tt for s, tt in zip(S, t)]
        allerr += e
        out["size_only"][fam] = {"a": float(a), "b": float(b), "n_train": len(rows),
                                 "train_rel_err_median": median(e), "train_rel_err_max": max(e)}
    out["size_only_all"] = {"train_rel_err_median": median(allerr), "train_rel_err_max": max(allerr)}
    (d / "model.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    from collections import Counter
    print("train rows per experiment", Counter(r["experiment"] for r in train))


if __name__ == "__main__":
    main()
