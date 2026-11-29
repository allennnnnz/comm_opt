"""Validate all launches and analyze launch-paired wide-row timing."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

from bench import DTYPE, HIDDEN, IMPLS, SEEDS, TOKENS, cell_fields, cell_order, m20

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
spec = importlib.util.spec_from_file_location("m20_analysis", EXP.parent / "M20_single_pass_read" / "analyze.py")
m20_analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m20_analysis)
finite, statistics = m20_analysis.finite, m20_analysis.statistics
COHORTS = ("block0", "owner_longest", "other_longest", "longest")
PHASES = (*m20.PHASES, "after_pull", "send_receive", "total")


def validate_row(row, expected, index, phases):
    if (row["error"] or row["order"] != index or row["ctas"] != m20.BLOCKS
            or row["bytes"] != expected["tokens"] * HIDDEN * 2
            or any(row[key] != value for key, value in expected.items())):
        raise ValueError(f"invalid cell {expected}: {row['error']}")
    times = m20_analysis.rank_values(row, "per_rank_us", strict=True)
    errors = m20_analysis.rank_values(row, "per_rank_rel_err")
    if (row["max_us"] != max(times) or row["max_rel_err"] != max(errors) or max(errors) > m20.ERROR_LIMIT
            or row["sm_mhz"] != [m20.EXPECTED_SM_MHZ] * m20.WORLD
            or not isinstance(row["stamps"], list) or len(row["stamps"]) != m20.WORLD):
        raise ValueError(f"invalid timing, correctness, or clocks for {expected}")
    for stamp in row["stamps"]:
        if row["impl"].startswith("P_"):
            if stamp is not None:
                raise ValueError(f"timestamps in a plain cell {expected}")
        elif (not isinstance(stamp, dict) or stamp.keys() != set(COHORTS)
              or any(stamp[cohort].keys() != set(phases) or not all(finite(v, 0) for v in stamp[cohort].values())
                     for cohort in COHORTS)):
            raise ValueError(f"invalid phase timestamps for {expected}")
    return row


def read_launch(path, seed, phases):
    data = json.loads(path.read_text())
    order = [cell_fields(*cell) for cell in cell_order(seed)]
    if data["seed"] != seed or not data["complete"] or data["error"] or data["order"] != order:
        raise ValueError(f"{path.name}: inconsistent launch metadata")
    validate_row(data["discarded"], order[0], -1, phases)
    return {(row["impl"], row["tokens"]): validate_row(row, expected, index, phases)
            for index, (row, expected) in enumerate(zip(data["rows"], order, strict=True))}


def paired(one, two):
    return statistics([a - b for a, b in zip(one, two, strict=True)])


def sign(result):
    lower, upper = result["ci99"]
    return 1 if lower > 0 else -1 if upper < 0 else 0


def summarize(launches, tokens, phase_names):
    def samples(impl):
        return [launch[impl, tokens] for launch in launches]

    times = {impl: [row["max_us"] for row in samples(impl)] for impl in IMPLS}
    plain = paired(times["P_one_c64"], times["P_two_c64"])
    stamped = paired(times["S_one_c64"], times["S_two_c64"])
    def gaps(prefix):
        return [one - two for one, two in zip(times[f"{prefix}_one_c64"], times[f"{prefix}_two_c64"], strict=True)]

    gap_shift = paired(gaps("S"), gaps("P"))
    overhead = {mode: statistics([100 * (a / b - 1) for a, b in zip(
                times[f"S_{mode}_c64"], times[f"P_{mode}_c64"], strict=True)]) for mode in ("one", "two")}
    phases = {}
    for cohort in COHORTS:
        phases[cohort] = {}
        for phase in phase_names:
            two, one = ([max(rank[cohort][phase] for rank in row["stamps"])
                         for row in samples(f"S_{mode}_c64")] for mode in ("two", "one"))
            phases[cohort][phase] = dict(two_median=median(two), one_median=median(one), one_minus_two=paired(one, two))
    return dict(
        measurements={impl: statistics(values, duration=True) for impl, values in times.items()},
        plain_one_minus_two=plain, stamped_one_minus_two=stamped, stamped_gap_shift=gap_shift,
        stamp_overhead_pct=overhead,
        phase_eligible=sign(plain) != 0 and sign(plain) == sign(stamped)
        and all(abs(value["median"]) <= 10 for value in overhead.values()),
        phases=phases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    status = json.loads((args.run / "status.json").read_text())
    if not status["complete"] or status["error"] or status["completed_launches"] != len(SEEDS):
        raise ValueError(f"formal run not complete: {status}")
    stamp_level = json.loads((args.run / "build.json").read_text()).get("stamp_level", 1)
    phases = (*PHASES, "norm_total") if stamp_level == 2 else PHASES
    launches = [read_launch(args.run / f"launch_{seed:02d}.json", seed, phases) for seed in SEEDS]
    phase_names = [phase for phase in phases if stamp_level != 2 or phase not in {"push", "recv_wait"}]
    data = dict(source=str(args.run.resolve()), stamp_level=stamp_level,
                cells={tokens: summarize(launches, tokens, phase_names) for tokens in TOKENS})
    output = ROOT / "figures" / EXP.name / args.run.name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.json").open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for tokens, cell in data["cells"].items():
        print(f"{tokens} tokens, phase eligible={cell['phase_eligible']}")
        for tag in ("plain_one_minus_two", "stamped_one_minus_two", "stamped_gap_shift"):
            stat = cell[tag]
            print(f"  {tag}: {stat['median']:+.3f} us 99% CI {stat['ci99']}")
        for phase in phase_names:
            stat = cell["phases"]["owner_longest"][phase]["one_minus_two"]
            print(f"  {phase}: {stat['median']:+.3f} us 99% CI {stat['ci99']}")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
