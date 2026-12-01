"""M27 part 1: per-boundary idle gaps from E03 nsys data (CPU only). Usage: part1_gaps.py <outdir>
Reuses classify/case_launches from exp/E03_C_overlap_bound/analyze.py; same steady window (L[-70:-20], GPU 0)."""
import json, sqlite3, subprocess, sys, statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "/home/rogerlee/comm_opt/exp/E03_C_overlap_bound")
import analyze as A

RES = Path("/home/rogerlee/comm_opt/results/E03_C_overlap_bound/20261201_204335_960151")
SCR = Path("/tmp/m27_scratch"); SCR.mkdir(exist_ok=True)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PROJ = A.PROJ

def label(L):
    kinds = [A.classify(n) for _, _, n in L]; labs = []; gi = 0
    for (a, b, n), k in zip(L, kinds):
        if k == "gemm": labs.append("gemm_" + PROJ[gi % 4]); gi += 1
        elif k == "other": labs.append("other:" + n[:40])
        else: labs.append(k)
    return labs

data = {}  # (size,arm) -> list over reps of dict
for size in (16, 32, 64):
    for arm in ("stock", "fused"):
        for r in range(3):
            rep = RES / f"nsys_{size}_{arm}_r{r}.nsys-rep"
            sql = SCR / (rep.stem + ".sqlite")
            if not sql.exists():
                subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(sql), str(rep)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            db = sqlite3.connect(sql)
            g, L = A.case_launches(db); sel = L[-70:-20]
            pair = defaultdict(list); names = defaultdict(int); tot_gap = []; nk = []
            for li, l in enumerate(sel):
                labs = label(l); tg = 0
                for n in l: pass
                for (a, b, n) in l: names[n] += 1
                for i in range(len(l) - 1):
                    gp = max(0, l[i + 1][0] - l[i][1]); tg += gp
                    pair[(labs[i], labs[i + 1])].append(gp)
                if li + 1 < len(sel):  # step boundary
                    gp = max(0, sel[li + 1][0][0] - l[-1][1]); pair[(labs[-1] + "|STEPEND", "STEPSTART|" + label(sel[li+1])[0])].append(gp)
                tot_gap.append(tg); nk.append(len(l))
            data[(size, arm, r)] = dict(pair=pair, names=names, gap=tot_gap, nk=nk, nsteps=len(sel))
            db.close()

summ = {}
lines = []
for size in (16, 32, 64):
    per = {}
    for arm in ("stock", "fused"):
        reps = [data[(size, arm, r)] for r in range(3)]
        agg = defaultdict(lambda: [0.0, 0.0, []])  # per-step us, count/step, all gaps
        for d in reps:
            for k, v in d["pair"].items():
                agg[k][0] += sum(v) / d["nsteps"] / 3 / 1000
                agg[k][1] += len(v) / d["nsteps"] / 3
                agg[k][2] += v
        per[arm] = dict(agg=agg, gap=st.mean(x for d in reps for x in d["gap"]) / 1000,
                        nk=st.mean(x for d in reps for x in d["nk"]),
                        names={n: c / reps[0]["nsteps"] / 3 for d in reps for n, c in d["names"].items()} )
        nm = defaultdict(float)
        for d in reps:
            for n, c in d["names"].items(): nm[n] += c / d["nsteps"] / 3
        per[arm]["names"] = dict(nm)
    d_gap = per["fused"]["gap"] - per["stock"]["gap"]
    lines.append(f"== size {size}: gap/step stock {per['stock']['gap']:.1f} us fused {per['fused']['gap']:.1f} us diff {d_gap:+.1f}; kernels/step stock {per['stock']['nk']:.1f} fused {per['fused']['nk']:.1f}")
    rows = []
    for arm in ("stock", "fused"):
        for k, (us, c, gaps) in per[arm]["agg"].items():
            rows.append(dict(size=size, arm=arm, prev=k[0], next=k[1], us_per_step=us, count_per_step=c, median_gap_us=st.median(gaps) / 1000))
    # compare by pair, grouped to class-level pair (strip gemm proj) for readability
    def cls(s): return s.split("_")[0] if s.startswith("gemm") else s
    cmp = defaultdict(lambda: {"stock": [0, 0], "fused": [0, 0]})
    for r in rows:
        key = (cls(r["prev"]), cls(r["next"]))
        cmp[key][r["arm"]][0] += r["us_per_step"]; cmp[key][r["arm"]][1] += r["count_per_step"]
    tab = sorted(((k, v["fused"][0] - v["stock"][0], v) for k, v in cmp.items()), key=lambda x: -abs(x[1]))
    for k, dd, v in tab[:10]:
        lines.append(f"  {k[0]:>10}->{k[1]:<10} stock {v['stock'][0]:7.1f}us ({v['stock'][1]:5.1f}/step) fused {v['fused'][0]:7.1f}us ({v['fused'][1]:5.1f}/step) diff {dd:+7.1f}")
    summ[size] = dict(rows=rows, gap_stock=per["stock"]["gap"], gap_fused=per["fused"]["gap"], nk=(per["stock"]["nk"], per["fused"]["nk"]),
                      kernel_names=dict(stock=per["stock"]["names"], fused=per["fused"]["names"]))
    # fine-grained (with projection) top diffs
    fine = defaultdict(lambda: {"stock": [0, 0, []], "fused": [0, 0, []]})
    for r in rows: fine[(r["prev"], r["next"])][r["arm"]] = [r["us_per_step"], r["count_per_step"], r["median_gap_us"]]
    ft = sorted(fine.items(), key=lambda kv: -abs(kv[1]["fused"][0] - kv[1]["stock"][0]))[:8]
    lines.append("  -- fine (with projection):")
    for k, v in ft:
        s, f = v["stock"], v["fused"]
        lines.append(f"  {k[0]}->{k[1]}: stock {s[0]:.1f}us n={s[1]:.1f} med={s[2] if s[2] else 0:.2f}us | fused {f[0]:.1f}us n={f[1]:.1f} med={f[2] if f[2] else 0:.2f}us")
    ns, nf = per["stock"]["names"], per["fused"]["names"]
    lines.append("  kernel names per step (stock): " + "; ".join(f"{n[:45]}={c:.1f}" for n, c in sorted(ns.items(), key=lambda x: -x[1])[:8]))
    lines.append("  kernel names per step (fused): " + "; ".join(f"{n[:45]}={c:.1f}" for n, c in sorted(nf.items(), key=lambda x: -x[1])[:8]))
    only_f = [n for n in nf if n not in ns]; only_s = [n for n in ns if n not in nf]
    lines.append(f"  only in fused: {only_f}; only in stock: {only_s}")
(out / "part1_summary.json").write_text(json.dumps(summ, indent=1, default=str))
(out / "part1_report.txt").write_text("\n".join(lines))
print("\n".join(lines))
