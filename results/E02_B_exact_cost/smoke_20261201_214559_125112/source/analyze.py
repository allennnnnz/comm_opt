"""E02 analysis: per-cell medians, paired differences (99% CI), retention ratio, bitwise-equality and error checks.
Usage: analyze.py <results_dir> <figures_dir>
"""
import importlib.util
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("m20_analyze", ROOT / "exp/M20_single_pass_read/analyze.py")
m20a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m20a)

WIDTHS, TOKENS = (5120, 8192), (1, 2, 4, 8, 16, 32, 64)
MAIN = (16, 32, 64)
LIMIT = 2 ** -5


def main():
    res, fig = Path(sys.argv[1]), Path(sys.argv[2])
    fig.mkdir(parents=True, exist_ok=True)
    status = json.loads((res / "status.json").read_text())
    launches = {}
    for f in sorted(res.glob("launch_??.json")):
        d = json.loads(f.read_text())
        if d["complete"] and not d["error"]:
            launches[d["seed"]] = d
    cells, bit_fail, err = [], [], []
    for h in WIDTHS:
        for t in TOKENS:
            us = {impl: [] for impl in ("U_vllm", "P_proto", "C_consist")}
            for seed, d in sorted(launches.items()):
                for r in d["rows"]:
                    if r["hidden"] == h and r["tokens"] == t:
                        us[r["impl"]].append((seed, r["max_us"], r["max_rel_err"], r["correct"]))
                        if r["impl"] == "C_consist":
                            for rk, b in enumerate(r["bitwise"]):
                                for scale, v in b.items():
                                    if not (v["out"] and v["residual"]):
                                        bit_fail.append(dict(seed=seed, hidden=h, tokens=t, rank=rk, scale=scale, **v))
            seeds = sorted(set(s for s, *_ in us["U_vllm"]))
            val = {i: {s: v for s, v, *_ in us[i]} for i in us}
            dP = [val["U_vllm"][s] - val["P_proto"][s] for s in seeds]
            dC = [val["U_vllm"][s] - val["C_consist"][s] for s in seeds]
            dPC = [val["C_consist"][s] - val["P_proto"][s] for s in seeds]
            ret_point = st.median(dC) / st.median(dP)
            rng = random.Random(h * 100 + t)
            boot = []
            for _ in range(10000):
                idx = [rng.randrange(len(seeds)) for _ in seeds]
                a, b = st.median(dP[i] for i in idx), st.median(dC[i] for i in idx)
                if a != 0:
                    boot.append(b / a)
            boot.sort()
            cell = dict(hidden=h, tokens=t, main=t in MAIN, n=len(seeds), bytes=h * t * 2, policy=("two" if h == 8192 and t == 64 else "one"),
                        median_us={i: st.median(val[i].values()) for i in us},
                        timing={i: m20a.statistics(list(val[i].values()), duration=True) for i in us},
                        paired_U_minus_P=m20a.statistics(dP), paired_U_minus_C=m20a.statistics(dC),
                        paired_C_minus_P=m20a.statistics(dPC),
                        retention=ret_point, retention_boot99=[boot[int(0.005 * len(boot))], boot[int(0.995 * len(boot))]],
                        max_rel_err={i: max(e for _, _, e, _ in us[i]) for i in us},
                        all_correct={i: all(c for *_, c in us[i]) for i in us},
                        C_faster_than_U_ci_lower_gt0=m20a.statistics(dC)["ci99"][0] > 0)
            cells.append(cell)
            for i in ("P_proto", "C_consist"):
                if cell["max_rel_err"][i] > LIMIT:
                    err.append((h, t, i, cell["max_rel_err"][i]))
    main_cells = [c for c in cells if c["main"]]
    summary = dict(status=status, launches_used=sorted(launches), cells=cells,
                   main_retention=[(c["hidden"], c["tokens"], c["retention"]) for c in main_cells],
                   main_retention_median=st.median(c["retention"] for c in main_cells),
                   main_all_C_faster=all(c["C_faster_than_U_ci_lower_gt0"] for c in main_cells),
                   bitwise_failures=bit_fail, n_bitwise_checks=sum(len(d["rows"]) for d in launches.values()) // 3 * 8 * 2,
                   bitwise_all_equal_main=not [b for b in bit_fail if b["tokens"] in MAIN],
                   bitwise_all_equal_every_cell=not bit_fail, error_over_limit=err)
    (fig / "summary.json").write_text(json.dumps(summary, indent=1))
    hdr = f"{'H':>5} {'T':>3} {'U us':>8} {'P us':>8} {'C us':>8} {'U-P med [99%CI]':>26} {'U-C med [99%CI]':>26} {'ret':>6}"
    lines = [hdr]
    for c in cells:
        p, q = c["paired_U_minus_P"], c["paired_U_minus_C"]
        lines.append(f"{c['hidden']:>5} {c['tokens']:>3} {c['median_us']['U_vllm']:8.2f} {c['median_us']['P_proto']:8.2f} "
                     f"{c['median_us']['C_consist']:8.2f} {p['median']:+7.2f} [{p['ci99'][0]:+6.2f},{p['ci99'][1]:+6.2f}] "
                     f"{q['median']:+7.2f} [{q['ci99'][0]:+6.2f},{q['ci99'][1]:+6.2f}] {c['retention']:6.3f}{'*' if c['main'] else ''}")
    (fig / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("main-cell retention median:", summary["main_retention_median"], "bitwise failures:", len(bit_fail),
          "error over limit:", err)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    for h, col in zip(WIDTHS, ("C0", "C1")):
        cs = [c for c in cells if c["hidden"] == h]
        ax[0].plot([c["tokens"] for c in cs], [c["retention"] for c in cs], "o-", color=col, label=f"H={h}")
        for key, ls in (("U_vllm", "-"), ("P_proto", "--"), ("C_consist", ":")):
            ax[1].plot([c["tokens"] for c in cs], [c["median_us"][key] for c in cs], ls, color=col,
                       label=f"{key} H={h}" if True else None)
    ax[0].axhline(0.8, color="k", ls=":", lw=0.8)
    ax[0].set_xscale("log", base=2); ax[1].set_xscale("log", base=2)
    ax[0].set_xlabel("tokens"); ax[0].set_ylabel("retention = med(U-C)/med(U-P)"); ax[0].legend()
    ax[1].set_xlabel("tokens"); ax[1].set_ylabel("median slowest-rank time per call (us)"); ax[1].legend(fontsize=6)
    f.tight_layout(); f.savefig(fig / "e02_retention.png", dpi=140)


if __name__ == "__main__":
    main()
