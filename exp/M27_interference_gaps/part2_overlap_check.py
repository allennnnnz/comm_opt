"""Overlap confirmation from the nsys capture: on GPU 0, fraction of fused_ar_norm kernel time that overlaps a Marlin kernel."""
import sqlite3, subprocess, sys
from pathlib import Path
rep = Path(sys.argv[1]); out = Path(sys.argv[2]); sql = Path("/tmp/m27_scratch") / (rep.stem + ".sqlite")
if not sql.exists():
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(sql), str(rep)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
db = sqlite3.connect(sql); s = dict(db.execute("select id,value from StringIds"))
lines = []
for dev in range(8):
    rows = db.execute("select start,end,shortName,streamId,graphId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start", (dev,)).fetchall()
    ar = [(a, b, st) for a, b, n, st, g in rows if s[n].startswith("fused_ar_norm") and g]
    ml = [(a, b, st) for a, b, n, st, g in rows if "arlin" in s[n] and g]
    if not ar or not ml: continue
    ar_t = sum(b - a for a, b, _ in ar); ov = 0; j = 0
    ml.sort()
    for a, b, _ in ar:
        for c, d, _ in ml:
            lo, hi = max(a, c), min(b, d)
            if hi > lo: ov += hi - lo
    # launch-level: span of the graph executions vs sum of kernel times
    lines.append(f"GPU{dev}: AR kernels {len(ar)} ({ar_t/1e3:.0f} us total), Marlin kernels {len(ml)}, overlap AR&Marlin {ov/1e3:.0f} us = {100*ov/ar_t:.1f}% of AR time; AR streams {sorted({x[2] for x in ar})}, Marlin streams {sorted({x[2] for x in ml})}")
(out / "overlap_check.txt").write_text("\n".join(lines)); print("\n".join(lines))
