"""E03 analysis. Subcommands:
  extract <results_dir> <figures_dir>   export each nsys rep to a scratch sqlite, reduce to per-step JSON, delete sqlite
  summarize <results_dir> <figures_dir> compute TPOT, hideable bound, DRAM idle, weight bytes -> summary.json/table
"""
import json
import math
import re
import sqlite3
import statistics as st
import subprocess
import sys
from pathlib import Path

PROJ = ["qkv", "o", "gate_up", "down"]
STEADY = 50
CODE = {'gemm': 'G', 'attention': 'T', 'ar': 'R', 'norm': 'N', 'fused_arnorm': 'F', 'other': 'O'}
L2_BYTES = 40 * 2**20
SCRATCH = Path("/tmp/e03_scratch")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def classify(name):
    if name.startswith("Marlin") or "marlin" in name.lower():
        return "gemm"
    if name.startswith("flash_fwd"):
        return "attention"
    if name.startswith("cross_device_reduce"):
        return "ar"
    if name == "fused_ar_norm_kernel":
        return "fused_arnorm"
    if "rms_norm" in name:
        return "norm"
    return "other"


def case_launches(db, dev=0):
    s = dict(db.execute("select id,value from StringIds"))
    rows = db.execute("select start,end,shortName,graphId,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL "
                      "where deviceId=? and graphId is not null and graphId!=0 order by start", (dev,)).fetchall()
    by_graph = {}
    for r in rows:
        by_graph.setdefault(r[3], []).append(r)
    launches = {}
    for g, rs in by_graph.items():
        first, cur, out = rs[0][4], [], []
        for r in rs:
            if r[4] == first and cur:
                out.append(cur)
                cur = []
            cur.append(r)
        out.append(cur)
        launches[g] = [[(a, b, s[c]) for a, b, c, _, _ in L] for L in out]
    cand = {g: L for g, L in launches.items() if len(L) >= 80}
    g = max(cand, key=lambda g: cand[g][-1][-1][1])
    return g, cand[g]


def step_stats(L, nxt_start):
    """One graph launch on one stream: categories, AR+norm groups, gaps."""
    kinds = [classify(n) for _, _, n in L]
    t0, t1 = L[0][0], L[-1][1]
    cat = {"gemm_qkv": 0, "gemm_o": 0, "gemm_gate_up": 0, "gemm_down": 0, "attention": 0, "arnorm": 0, "other": 0}
    gi = 0
    for (a, b, n), k in zip(L, kinds):
        d = b - a
        if k == "gemm":
            cat["gemm_" + PROJ[gi % 4]] += d
            gi += 1
        elif k in ("ar", "norm", "fused_arnorm"):
            cat["arnorm"] += d
        elif k == "attention":
            cat["attention"] += d
        else:
            cat["other"] += d
    gaps = sum(max(0, L[i + 1][0] - L[i][1]) for i in range(len(L) - 1))
    groups, i = [], 0
    while i < len(L):
        k = kinds[i]
        if k == "fused_arnorm":
            j = i
        elif k == "ar" and i + 1 < len(L) and kinds[i + 1] == "norm":
            j = i + 1
        elif k == "ar":
            j = i
        else:
            i += 1
            continue
        arn = sum(L[m][1] - L[m][0] for m in range(i, j + 1))
        intra = sum(max(0, L[m + 1][0] - L[m][1]) for m in range(i, j))
        before = max(0, L[i][0] - L[i - 1][1]) if i > 0 else 0
        after = max(0, L[j + 1][0] - L[j][1]) if j + 1 < len(L) else 0
        nxt = L[j + 1][1] - L[j + 1][0] if j + 1 < len(L) and kinds[j + 1] == "gemm" else 0
        ng = sum(1 for m in range(i) if kinds[m] == "gemm")
        nproj = PROJ[ng % 4] if nxt else None
        groups.append(dict(next_proj=nproj, start=L[i][0], end=L[j][1], arn=arn, intra=intra, before=before, after=after, next_gemm=nxt))
        i = j + 1
    hide_min = sum(min(g["arn"], g["next_gemm"]) for g in groups)
    hide_gap = sum(g["before"] + g["after"] + g["intra"] for g in groups)
    return dict(span=t1 - t0, period=(nxt_start - t0) if nxt_start else None, cat=cat, gaps=gaps,
                n_kernels=len(L), n_groups=len(groups), kern=[(a, b, CODE[k]) for (a, b, _), k in zip(L, kinds)], hide_min=hide_min, hide_gap=hide_gap,
                arn_total=sum(g["arn"] for g in groups), groups=groups, t0=t0, t1=t1)


def extract_one(rep, outdir, gm):
    SCRATCH.mkdir(exist_ok=True)
    sql = SCRATCH / (rep.stem + ".sqlite")
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(sql), str(rep)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    db = sqlite3.connect(sql)
    g, L = case_launches(db)
    sel = L[-70:-20]
    steps = [step_stats(l, sel[i + 1][0][0] if i + 1 < len(sel) else None) for i, l in enumerate(sel)]
    rec = dict(rep=rep.name, graph_id=g, n_launches=len(L), n_steady=len(steps), kernels_per_launch=len(sel[0]),
               steps=steps)
    # per-step stats on all 8 devices for the same time window is not extracted; device 0 only.
    if gm:
        rec["gpu_metrics"] = gpu_metrics(db, steps)
    (outdir / (rep.stem + ".json")).write_text(json.dumps(rec))
    db.close()
    sql.unlink()
    return rec


def gpu_metrics(db, steps):
    """Samples (timestamp, DRAM read %, DRAM write %, SMs active %) of the steady window for every GPU typeId."""
    t0, t1 = steps[0]["t0"], steps[-1]["t1"]
    out = {}
    for (tid,) in db.execute("select distinct typeId from TARGET_INFO_GPU_METRICS order by typeId").fetchall():
        d = {}
        for mid, key in ((18, "read"), (19, "write"), (3, "smact")):
            d[key] = db.execute("select timestamp, value from GPU_METRICS where typeId=? and metricId=? and "
                                "timestamp between ? and ? order by timestamp",
                                (tid, mid, t0 - 200_000, t1 + 200_000)).fetchall()
        out[str(tid)] = d
    return out



def weight_bytes(cfg_path):
    c = json.loads(Path(cfg_path).read_text())
    h, inter, nh, nkv, hd = (c["hidden_size"], c["intermediate_size"], c["num_attention_heads"],
                             c["num_key_value_heads"], c["hidden_size"] // c["num_attention_heads"])
    tp, g = 8, c["quantization_config"]["group_size"]
    shapes = {"qkv": (h, (nh // tp + 2 * max(1, nkv // tp)) * hd), "o": (nh // tp * hd, h),
              "gate_up": (h, 2 * inter // tp), "down": (inter // tp, h)}
    out = {}
    for k, (i, o) in shapes.items():
        qweight, scales, zeros = i * o // 2, (i // g) * o * 2, (i // g) * (o // 8) * 4
        out[k] = dict(in_features=i, out_features=o, qweight=qweight, scales=scales, zeros=zeros,
                      total=qweight + scales + zeros, frac_of_L2=(qweight + scales + zeros) / L2_BYTES)
    return out


def ci(xs):
    n = len(xs)
    m = st.mean(xs)
    if n < 2:
        return dict(mean=m, lo=None, hi=None, n=n)
    h = T95[n - 1] * st.stdev(xs) / math.sqrt(n)
    return dict(mean=m, lo=m - h, hi=m + h, n=n)


def tpot_summary(res):
    out = {}
    for f in sorted(res.glob("tpot_*.json")):
        if f.name.endswith(".launch.json") or "gpu_" in f.name or "execution" in f.name:
            continue
        d = json.loads(f.read_text())
        if not d.get("complete"):
            continue
        reqs = d["workloads"][0]["requests"]
        per = []
        for r in reqs:
            ch = [c for c in r["chunks"] if c["token_ids"]]
            per.append((ch[-1]["received_ns"] - ch[0]["received_ns"]) / (len(r["token_ids"]) - 1) / 1e6)
        rep = int(re.search(r"_r(\d+)", f.name).group(1))
        out.setdefault((d["arm"], d["size"]), {})[rep] = st.median(per)
    return out


def interval_mean(samples, intervals, shift):
    """Time-weighted mean of sampled values over intervals; each sample covers [t+shift-P, t+shift]."""
    ts = [t for t, _ in samples]
    P = st.median(b - a for a, b in zip(ts, ts[1:]))
    num = den = 0.0
    import bisect
    for a, b in intervals:
        lo = bisect.bisect_left(ts, a - shift - 0) - 1
        hi = bisect.bisect_right(ts, b + P)
        for k in range(max(lo, 0), min(hi, len(ts))):
            s0 = ts[k] + shift - P
            s1 = ts[k] + shift
            ov = min(b, s1) - max(a, s0)
            if ov > 0:
                num += ov * samples[k][1]
                den += ov
    return (num / den if den else None), den


def gm_summary(rec):
    steps = rec["steps"]
    ivs = {"arnorm": [], "gemm": [], "attention": [], "other": []}
    for s in steps:
        for a, b, k in s["kern"]:
            ivs[{"G": "gemm", "T": "attention", "R": "arnorm", "N": "arnorm", "F": "arnorm", "O": "other"}[k]].append((a, b))
    res = {}
    for conv, shift in (("sample_ends_at_timestamp", 0), ("sample_starts_at_timestamp", None)):
        per_cat = {}
        for cat, iv in ivs.items():
            vals = {"dram_busy_pct": [], "smact_pct": []}
            for tid, d in rec["gpu_metrics"].items():
                P = st.median(b - a for (a, _), (b, _) in zip(d["read"], d["read"][1:]))
                sh = 0 if shift == 0 else P
                rd, _ = interval_mean(d["read"], iv, sh)
                wr, _ = interval_mean(d["write"], iv, sh)
                sm, _ = interval_mean(d["smact"], iv, sh)
                vals["dram_busy_pct"].append(min(100.0, rd + wr))
                vals["smact_pct"].append(sm)
            per_cat[cat] = {k: dict(mean=st.mean(v), min=min(v), max=max(v)) for k, v in vals.items()}
            per_cat[cat]["dram_idle_pct_mean"] = 100 - per_cat[cat]["dram_busy_pct"]["mean"]
            per_cat[cat]["time_ns_total"] = sum(b - a for a, b in iv)
        res[conv] = per_cat
    return res


def summarize(res, fig):
    cfgp = Path("/tmp/commopt-m25-models/Qwen2.5-32B-Instruct-AWQ/config.json")
    wb = weight_bytes(cfgp)
    peak_bw = 2.039e12  # bytes/s, TARGET_INFO_GPU.memoryBandwidth of the A100-SXM4-80GB
    out = dict(weight_bytes_per_rank=wb, l2_bytes=L2_BYTES, peak_dram_Bps=peak_bw, tpot={}, nsys={}, gm={})
    tp = tpot_summary(res)
    for (arm, size), reps in sorted(tp.items()):
        out["tpot"].setdefault(str(size), {})[arm] = dict(per_launch_ms=reps, **{"ci95": ci(list(reps.values()))})
    for size in (16, 32, 64):
        a, b = tp.get(("stock", size), {}), tp.get(("fused", size), {})
        common = sorted(set(a) & set(b))
        if common:
            diffs = [(a[r] - b[r]) for r in common]
            out["tpot"][str(size)]["paired_stock_minus_fused_ms"] = dict(diffs=diffs, ci95=ci(diffs),
                                                                         pct=[100 * (a[r] - b[r]) / a[r] for r in common])
    per = {}
    for f in sorted(fig.glob("nsys_*.json")) + sorted(fig.glob("gm_*.json")):
        rec = json.loads(f.read_text())
        m = re.match(r"(nsys|gm)_(\d+)_(stock|fused)_r(\d+)", f.stem)
        kind, size, arm, rep = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        S = rec["steps"]
        avg = lambda key: st.mean(s[key] for s in S)
        cat = {k: st.mean(s["cat"][k] for s in S) for k in S[0]["cat"]}
        hide = avg("hide_min") + avg("hide_gap")
        row = dict(kind=kind, rep=rep, kernels_per_launch=rec["kernels_per_launch"], n_steady=len(S),
                   span_us=avg("span") / 1e3, period_us=st.mean(s["period"] for s in S if s["period"]) / 1e3,
                   cat_us={k: v / 1e3 for k, v in cat.items()}, gaps_us=avg("gaps") / 1e3,
                   arn_total_us=avg("arn_total") / 1e3, hide_min_us=avg("hide_min") / 1e3,
                   hide_gap_us=avg("hide_gap") / 1e3, hide_total_us=hide / 1e3,
                   bound_pct_of_span=100 * hide / avg("span"), bound_pct_of_period=100 * hide /
                   st.mean(s["period"] for s in S if s["period"]),
                   bound_min_only_pct_of_span=100 * avg("hide_min") / avg("span"))
        # prefetch estimate: idle DRAM fraction applied in each AR+norm window (descriptive)
        per.setdefault((size, arm), []).append(row)
        if kind == "gm":
            out["gm"].setdefault(str(size), {})[arm] = gm_summary(rec)
            gmrow = dict(row)
            out["gm"][str(size)][arm]["_row"] = gmrow
    prefetch = {}
    for f in sorted(fig.glob("gm_*.json")):
        m = re.match(r"gm_(\d+)_(stock|fused)_r(\d+)", f.stem)
        size, arm = int(m.group(1)), m.group(2)
        rec = json.loads(f.read_text())
        idle = out["gm"][str(size)][arm]["sample_ends_at_timestamp"]["arnorm"]["dram_idle_pct_mean"] / 100
        tot_saved = tot_low = tot_bytes = 0.0
        for s in rec["steps"]:
            for g in s["groups"]:
                if not g["next_proj"]:
                    continue
                w = wb[g["next_proj"]]["total"]
                got = min(idle * peak_bw * g["arn"] * 1e-9, L2_BYTES, w)
                tot_saved += g["next_gemm"] * got / w
                tot_low += got / peak_bw * 1e9
                tot_bytes += got
        prefetch.setdefault(str(size), {})[arm] = dict(
            avg_step_saved_us=tot_saved / len(rec["steps"]) / 1e3,
            pct_of_span=100 * tot_saved / sum(s["span"] for s in rec["steps"]),
            low_avg_step_saved_us=tot_low / len(rec["steps"]) / 1e3,
            low_pct_of_span=100 * tot_low / sum(s["span"] for s in rec["steps"]),
            avg_prefetched_MB_per_step=tot_bytes / len(rec["steps"]) / 1e6,
            avg_weight_MB_read_per_step=sum(wb[g["next_proj"]]["total"] for s in rec["steps"] for g in s["groups"] if g["next_proj"]) / len(rec["steps"]) / 1e6,
            low_model="saved = bytes_prefetched / peak_bw (DRAM transfer time only); high model: saved = next_gemm_time * bytes/weight_bytes",
            model="bytes_prefetched=min(idle_frac*peak_bw*ARN_time, L2, weight_bytes); saved=next_gemm_time*bytes/weight_bytes")
    out["prefetch_estimate"] = prefetch
    for (size, arm), rows in sorted(per.items()):
        nsys_rows = [r for r in rows if r["kind"] == "nsys"]
        out["nsys"].setdefault(str(size), {})[arm] = dict(
            per_launch=nsys_rows,
            median_bound_pct_of_span=st.median(r["bound_pct_of_span"] for r in nsys_rows) if nsys_rows else None,
            median_bound_pct_of_period=st.median(r["bound_pct_of_period"] for r in nsys_rows) if nsys_rows else None,
            median_span_us=st.median(r["span_us"] for r in nsys_rows) if nsys_rows else None)
    # cross-check (b): per-category stock - fused (median across nsys launches)
    xc = {}
    for size in (16, 32, 64):
        a = out["nsys"].get(str(size), {}).get("stock"); b = out["nsys"].get(str(size), {}).get("fused")
        if a and b and a["per_launch"] and b["per_launch"]:
            keys = list(a["per_launch"][0]["cat_us"])
            xc[str(size)] = dict(
                span_diff_us=st.median(r["span_us"] for r in a["per_launch"]) - st.median(r["span_us"] for r in b["per_launch"]),
                period_diff_us=st.median(r["period_us"] for r in a["per_launch"]) - st.median(r["period_us"] for r in b["per_launch"]),
                cat_diff_us={k: st.median(r["cat_us"][k] for r in a["per_launch"]) - st.median(r["cat_us"][k] for r in b["per_launch"]) for k in keys},
                gaps_diff_us=st.median(r["gaps_us"] for r in a["per_launch"]) - st.median(r["gaps_us"] for r in b["per_launch"]))
    out["crosscheck_stock_minus_fused"] = xc
    (fig / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def plot(out, fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cats = ["gemm_qkv", "gemm_o", "gemm_gate_up", "gemm_down", "attention", "arnorm", "other"]
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    xs, labels = [], []
    for i, size in enumerate((16, 32, 64)):
        for j, arm in enumerate(("stock", "fused")):
            d = out["nsys"].get(str(size), {}).get(arm)
            if not d or not d["per_launch"]:
                continue
            x = i * 3 + j
            bottom = 0
            for c in cats:
                v = st.median(r["cat_us"][c] for r in d["per_launch"]) / 1e3
                ax[0].bar(x, v, bottom=bottom, color=plt.cm.tab10(cats.index(c)), label=c if (i, j) == (0, 0) else None)
                bottom += v
            g = st.median(r["gaps_us"] for r in d["per_launch"]) / 1e3
            ax[0].bar(x, g, bottom=bottom, color="lightgray", label="gaps" if (i, j) == (0, 0) else None)
            xs.append(x); labels.append(f"{arm}\n{size}")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labels); ax[0].set_ylabel("ms per decode step (graph span)")
    ax[0].legend(fontsize=7)
    for arm, col in (("stock", "C0"), ("fused", "C1")):
        ys = [out["nsys"].get(str(s), {}).get(arm, {}).get("median_bound_pct_of_span") for s in (16, 32, 64)]
        ax[1].plot([16, 32, 64], ys, "o-", color=col, label=arm)
    ax[1].axhline(5, color="k", ls=":", lw=0.8)
    ax[1].set_xlabel("decode requests"); ax[1].set_ylabel("hideable bound, % of graph span"); ax[1].legend()
    f.tight_layout(); f.savefig(fig / "e03_breakdown_bound.png", dpi=140)

def main():
    cmd = sys.argv[1]
    if cmd == "extract":
        res, fig = Path(sys.argv[2]), Path(sys.argv[3])
        fig.mkdir(parents=True, exist_ok=True)
        for rep in sorted(res.glob(sys.argv[4] if len(sys.argv) > 4 else "*.nsys-rep")):
            if (fig / (rep.stem + ".json")).exists():
                continue
            rec = extract_one(rep, fig, rep.name.startswith("gm_"))
            print(rep.name, rec["graph_id"], rec["n_launches"], rec["kernels_per_launch"], flush=True)
    elif cmd == "summarize":
        res, fig = Path(sys.argv[2]), Path(sys.argv[3])
        out = summarize(res, fig)
        plot(out, fig)
        print(json.dumps({k: out[k] for k in ("tpot", "crosscheck_stock_minus_fused", "prefetch_estimate")}, indent=1)[:6000])


if __name__ == "__main__":
    main()
