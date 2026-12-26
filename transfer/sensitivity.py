"""Exploratory paired reader contrasts on the frozen weather replay.

For each reader, take interactive minus fixed expected regret. Subtract the
reference reader's difference on the same pairs. Positive values mean a less
favorable change for the first reader. Weight each pair equally, allowing
arbitrary dependence within a calendar year. The t approximation assumes
independent years and uses only 30 clusters. Intervals are pointwise 95%
intervals. Holm adjusts two-sided p-values across this separate family of
4 x 6 exploratory tests, including ties. It cannot undo post hoc selection.

Inference conditions on the stations, policies, prompts and reader outputs.
It neither measures variability over model runs nor isolates a causal effect
of reader accuracy. Annual totals suffice for this calculation but cannot
establish case alignment on their own. Run verify.py for a pair-level audit.
"""
import argparse
import csv
import math
from itertools import product
from pathlib import Path

from scipy.stats import t


ROOT = Path(__file__).resolve().parent
YEARS = range(1995, 2025)
BUDGETS = (1, 2, 4, 8, 12, 16)
MODELS = ("parser", "small", "qwen", "phi")
CONTRASTS = (("phi", "qwen"), ("small", "parser"), ("qwen", "parser"), ("phi", "parser"))


def annual_totals():
    remaining = set(product(MODELS, BUDGETS, ("fixed", "pilot_batch", "interactive"), YEARS))
    sizes, totals = {}, {}
    with (ROOT / "annual.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            year, n = int(row["year"]), int(row["n"])
            key = row["model"], int(row["B"]), row["method"], year
            if key not in remaining:
                raise ValueError(f"Unexpected or duplicate annual row {key}")
            remaining.remove(key)
            regret = float(row["regret"])
            if n <= 0 or sizes.setdefault(year, n) != n or not 0 <= regret < math.inf:
                raise ValueError(f"Inconsistent counts or invalid regret for {key}")
            totals[key] = n * regret
    if remaining or sum(sizes.values()) != 5467:
        raise ValueError("Incomplete annual grid or wrong test sample size")
    return sizes, totals


def compute():
    sizes, totals = annual_totals()
    n, g = sum(sizes.values()), len(sizes)
    critical = t.ppf(0.975, g - 1)

    def change(reader, budget, year):
        return (totals[reader, budget, "interactive", year]
                - totals[reader, budget, "fixed", year])

    rows = []
    for (model, reference), budget in product(CONTRASTS, BUDGETS):
        changes = {y: change(model, budget, y) - change(reference, budget, y) for y in YEARS}
        # Remove numerical noise when all annual contrasts vanish.
        if max(map(abs, changes.values())) < 1e-10:
            diff, se, p = 0., 0., 1.
        else:
            diff = math.fsum(changes.values()) / n
            ss = math.fsum((changes[y] - sizes[y] * diff) ** 2 for y in YEARS)
            se = math.sqrt(g / (g - 1) * ss) / n
            p = 2 * t.sf(abs(diff / se), g - 1) if se else 0.
        rows.append(dict(model=model, reference=reference, B=budget, n=n, years=g,
                         diff=diff, se=se, lo=diff - critical * se, hi=diff + critical * se,
                         p=p, holm=None))
    adjusted = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        adjusted = max(adjusted, min(1., row["p"] * (len(rows) - rank)))
        row["holm"] = adjusted
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the existing CSV without writing")
    check = parser.parse_args().check
    output = ROOT / "sensitivity.csv"
    rows = compute()
    if check:
        with output.open(encoding="utf-8-sig", newline="") as f:
            for actual, expected in zip(csv.DictReader(f), rows, strict=True):
                if actual.keys() != expected.keys():
                    raise ValueError("Unexpected sensitivity.csv columns")
                for k, value in expected.items():
                    if k in ("model", "reference", "B", "n", "years"):
                        valid = actual[k] == str(value)
                    else:
                        valid = math.isclose(float(actual[k]), value, rel_tol=1e-9)
                    if not valid:
                        raise ValueError(f"Wrong {k} in {actual}")
    else:
        with output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{'Verified' if check else 'Wrote'} {len(rows)} exploratory reader contrasts.")


if __name__ == "__main__":
    main()
