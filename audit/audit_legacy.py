"""Audit the old Trilemma metrics with Python 3.10+ standard library.
Usage: python audit_legacy.py path/to/trilemma [--out legacy_checks.csv]
No legacy code is run. Output contains only aggregates.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path, help="Folder containing Results/")
parser.add_argument("--out", type=Path, default=Path("legacy_checks.csv"))
args = parser.parse_args()
R = args.root / "Results"
A = R / "ablationandstatistical"
pdf = args.root / "PrivacyMAS.pdf"
if pdf.exists():
    print("PDF SHA-256", hashlib.sha256(pdf.read_bytes()).hexdigest())
ref = json.loads((A / "statistical_results.json").read_text("utf-8-sig"))
out = []


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def raw(stem):
    return read(R / f"{stem}_20250902_144000.csv")


def groups(rows, key):
    cells = defaultdict(list)
    for row in rows:
        cells[row[key]].append(row)
    return sorted(cells.items())


def add(table, domain, setting, name, value):
    out.append([table, domain, setting, name, format(value, ".12g")])


def check(x, y):
    if not math.isclose(x, y, rel_tol=1e-7):
        raise ValueError(f"Source mismatch: {x} vs {y}")


def avg(rows, name):
    return st.fmean(float(row[name]) for row in rows)


rows = raw("privacy_utility")
check(len(rows), 1600)
for eps, both in groups(rows, "epsilon"):
    for domain, subset in [("pooled", both), *groups(both, "domain")]:
        values = {}
        for method, rs in groups(subset, "mechanism"):
            blocks = defaultdict(list)
            for r in rs:
                blocks[r["domain"], r["run"]].append(int(r["episode"]))
            check(len(blocks), 4 if domain == "pooled" else 2)
            if any(sorted(indices) != list(range(50)) for indices in blocks.values()):
                raise ValueError("Unexpected episode indices")
            values[method] = [float(r["utility"]) for r in rs]
            for name in ["utility", "privacy_loss", "current_epsilon"]:
                add("1/6", domain, eps, method + "_" + name, avg(rs, name))
            add("1/6", domain, eps, method + "_success",
                st.fmean(r["success"] == "True" for r in rs))
        x, y = values["adaptive"], values["static"]
        pct = 100 * (st.fmean(x) / st.fmean(y) - 1)
        add("1/6", domain, eps, "utility_change_pct", pct)
        if domain != "pooled":
            continue
        # Descriptive reconstruction only. The episodes share run histories.
        n, m = len(x), len(y)
        check(len(set(x+y)), n+m)
        check(n, m)
        u = sum(a > b for a in x for b in y)
        z = (u - n*m/2 - 0.5) / math.sqrt(n*m*(n+m+1)/12)
        p = 0.5 * math.erfc(z / math.sqrt(2))
        d = (st.fmean(x)-st.fmean(y)) / math.sqrt((st.variance(x)+st.variance(y))/2)
        cell = ref["privacy_utility"]["epsilon_" + eps]
        for key, value in [("mean_static", st.fmean(y)), ("mean_adaptive", st.fmean(x)),
                           ("n_static", m), ("n_adaptive", n), ("improvement_pct", pct),
                           ("t_statistic", u), ("p_value", p), ("cohen_d", d)]:
            check(value, cell[key])
        for key, value in [("episodes_per_arm", n), ("pooled_U", u),
                           ("pooled_one_sided_p_diagnostic", p), ("pooled_Cohen_d", d)]:
            add("1/6", domain, eps, key, value)
add("6", "hypothetical", "5_by_5", "min_two_sided_exact_MWU_p", 2/math.comb(10, 5))

for row in raw("domain_specific"):
    pct = 100 * (float(row["adaptive"]) / float(row["static"]) - 1)
    check(pct, float(row["improvement"]))
    add("2/7", row["domain"], row["metric"], "relative_change_pct", pct)

for name, rs in groups(raw("attack_resistance"), "attack_type"):
    check(len(rs), 5)
    check(len(groups(rs, "intensity")), 5)
    diff = []
    for row in rs:
        x, y = float(row["static_success"]), float(row["adaptive_success"])
        check(1-x, float(row["static_resistance"]))
        check(1-y, float(row["adaptive_resistance"]))
        check(100*(x-y)/(1-x), float(row["resistance_improvement"]))
        diff.append(x-y)
    t = st.fmean(diff) * math.sqrt(5) / st.stdev(diff)
    # Exact two-sided Student t tail for df 4.
    u = abs(t) / math.sqrt(t*t+4)
    p = (1-u)**2 * (1+u/2)
    check(t, ref["attack_resistance"][name]["t_statistic"])
    check(p, ref["attack_resistance"][name]["p_value"])
    S, T = avg(rs, "static_success"), avg(rs, "adaptive_success")
    for key, value in [
        ("static_mean_success", S), ("adaptive_mean_success", T),
        ("mean_of_resistance_gains_pct", avg(rs, "resistance_improvement")),
        ("gain_in_mean_resistance_pct", 100*(S-T)/(1-S)),
        ("reduction_in_mean_success_pct", 100*(S-T)/S),
        ("paired_intensities_t", t), ("paired_intensities_p_diagnostic", p)]:
        add("3/8", rs[0]["domain"], name, key, value)

for row in raw("scalability"):
    for key in ("avg_time", "avg_utility", "avg_rounds", "success_rate"):
        ms = key == "avg_time"
        add("4", row["domain"], row["num_agents"], "ms" if ms else key,
            float(row[key]) * (1000 if ms else 1))

for study, split in [("adaptive_privacy", "config"), ("agent_sensitivity", "num_agents"),
                     ("attack_detection", "threshold"), ("environmental_learning", "config"),
                     ("hierarchical", "cluster_size"), ("privacy_mechanisms", "mechanism")]:
    rows = read(A / f"ablation_{study}_20250903_043823.csv")
    for label, rs in groups(rows, split):
        check(len(rs), 5)
        for metric in ("avg_utility", "success_rate", "detection_rate"):
            if metric in rs[0]:
                add("9/Fig5", "medical", study + "/" + label, metric, avg(rs, metric))

with args.out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["paper_table", "domain", "setting", "metric", "value"])
    writer.writerows(out)
print(f"Reconstructed stored episode and attack statistics and wrote {len(out)} checks.")
