"""M27 part 2 analysis. Usage: part2_analyze.py <results_dir> <figures_dir>. Reads launch_*.json only."""
import json, math, statistics as st, sys
from pathlib import Path
res, fig = Path(sys.argv[1]), Path(sys.argv[2]); fig.mkdir(parents=True, exist_ok=True)
T95 = {11: 2.201, 4: 2.776, 2: 4.303}
SPAN = {16: 7607, 32: 9075, 64: 12834}  # E03 fused-arm span us/step, figures/E03_C_overlap_bound/20261201_204335_960151/table.txt
LAYERS = 64
launches = [json.loads(p.read_text()) for p in sorted(res.glob("launch_*.json"))]
assert all(l["complete"] for l in launches)
def ci(xs):
    m = st.mean(xs); n = len(xs)
    h = T95[n - 1] * st.stdev(xs) / math.sqrt(n) if n > 1 else float("nan")
    return m, h
val = {}  # (mode,kind,T) -> list per launch
for l in launches:
    for r in l["rows"]:
        val.setdefault((r["mode"], r["kind"], r["tokens"]), []).append(r["max_us"])
n = len(launches)
out = [f"launches: {n}"]
sav, rows = {}, {}
for kind in ("qkv", "o", "gate_up", "down"):
    for t in (16, 32, 64):
        ar, g, b = val[("ar", None, t)], val[("gemm", kind, t)], val[("both", kind, t)]
        s = [x + y - z for x, y, z in zip(ar, g, b)]
        sav[kind, t] = s
        rows[kind, t] = dict(ar_med=st.median(ar), g_med=st.median(g), both_med=st.median(b), sav_med=st.median(s),
                             sav_mean_ci=ci(s), both_over_max=st.median(z / max(x, y) for x, y, z in zip(ar, g, b)),
                             g_slow=st.median(z - y for y, z in zip(g, b)))
out.append("kind t | AR_alone GEMM_alone makespan (median us, 12 launches) | saving med, mean+-95%CI | makespan/max(AR,G) | makespan-GEMM")
for (kind, t), r in rows.items():
    m, h = r["sav_mean_ci"]
    out.append(f"{kind:8s} {t:2d} | {r['ar_med']:6.2f} {r['g_med']:6.2f} {r['both_med']:6.2f} | {r['sav_med']:6.2f}, {m:6.2f}+-{h:4.2f} | {r['both_over_max']:.2f} | {r['g_slow']:+.2f}")
out.append("")
out.append("adjusted hideable fraction = 64*(saving[o->gate_up] + saving[down->qkv]) / E03 fused span; adjacency: AR after o_proj precedes gate_up, AR after down precedes qkv")
summary = {}
for t in (16, 32, 64):
    per = [LAYERS * (a + b) for a, b in zip(sav["gate_up", t], sav["qkv", t])]
    m, h = ci(per)
    frac = [x / SPAN[t] for x in per]
    fm, fh = ci(frac)
    # sensitivity: saving clipped at zero per pair, and the unadjusted-by-adjacency mean over four GEMM kinds
    clipped = [LAYERS * (max(0, a) + max(0, b)) / SPAN[t] for a, b in zip(sav["gate_up", t], sav["qkv", t])]
    allk = [LAYERS * 2 * st.mean(sav[k, t][i] for k in ("qkv", "o", "gate_up", "down")) / SPAN[t] for i in range(n)]
    summary[t] = dict(saving_us_per_step=m, ci=h, frac=fm, frac_ci=fh, frac_median=st.median(frac))
    out.append(f"T={t}: saving {m:7.1f}+-{h:5.1f} us/step; fraction mean {100*fm:5.2f}% +-{100*fh:4.2f} (median {100*st.median(frac):5.2f}%) of span {SPAN[t]}; "
               f"clipped {100*st.mean(clipped):5.2f}%; mean-of-4-kinds {100*st.mean(allk):5.2f}%")
out.append("sizes with fraction >= 5% (mean): " + str([t for t in summary if summary[t]["frac"] >= 0.05]))
(fig / "part2_summary.txt").write_text("\n".join(out))
(fig / "part2_summary.json").write_text(json.dumps(dict(rows={f"{k[0]}_{k[1]}": v for k, v in rows.items()}, adjusted=summary), indent=1, default=str))
print("\n".join(out))
