"""Offline audit of the four-desk policies. Run with python desks/verify.py.

Uses only public CSVs. Reader outputs and gold labels are inputs to this check.
No source texts, checkpoints, optimizer code or random sampling are required.
"""
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import fmean, stdev

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
from scipy.special import betainc, betaincinv

HERE = Path(__file__).resolve().parent
READERS = ("a", "b", "tfidf", "perfect")
BUDGETS = (1, 2, 4, 8, 12, 16)
METHODS = ("silent", "single", "equal_ternary", "fixed", "sequential")
TEST = range(32, 160)
INPUTS = tuple(product(range(3), repeat=4))
ANSWERS = (range(2), range(2), range(3))


def require(test, context):
    if not test:
        raise ValueError(context)


def compare(row, context, **expected):
    for field, value in expected.items():
        actual = row[field]
        if isinstance(value, str):
            ok = actual == value
        else:
            # Preserve sensitivity to very small p-values.
            tol = 1e-300 if field in ("p", "holm") else 2e-11
            ok = math.isclose(float(actual), value, abs_tol=tol, rel_tol=1e-10)
        require(ok, (context, field, actual, value))


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def indexed(name, keys, expected):
    rows = {}
    for row in read(name):
        key = tuple(row[k] for k in keys)
        require(key not in rows, (name, "duplicate key", key))
        rows[key] = row
    wanted = {tuple(map(str, t)) for t in expected}
    require(rows.keys() == wanted, (name, "missing or extra keys", rows.keys() ^ wanted))
    return rows


def team(labels):
    return (2 if 1 in labels else 0) + (1 if 2 in labels else 0)


def load_labels(name):
    table = indexed(name, ("episode", "desk"), product(range(160), range(4)))
    field = "truth" if name == "cases.csv" else "label"
    if field == "truth":
        previous = {int(r["id"]) for filename in ("../text/scores.csv", "../llm/baselines.csv")
                    for r in read(filename) if r["dataset"] == "fpb"}
        ids = {int(r["source_id"]) for r in table.values()}
        digests = {r["text_digest"] for r in table.values()}
        require(len(previous) == 192 and not previous & ids, "overlap with earlier cases")
        require(len(ids) == len(digests) == 640 and min(ids) >= 0, "case identifiers")
        require(all(re.fullmatch("[0-9a-f]{64}", d) for d in digests), "case digest")
        for (episode, desk), row in table.items():
            compare(row, (name, episode, desk), split="test" if int(episode) in TEST else "fit")
    require(all(r[field] in ("0", "1", "2") for r in table.values()), (name, "label"))
    return [tuple(int(table[str(e), str(i)][field]) for i in range(4)) for e in range(160)]


def calibration(gold, labels, metrics, reader):
    counts = Counter((y, z) for e in range(32) for y, z in zip(gold[e], labels[e]))
    hit = sum(counts[y, y] for y in range(3))
    for desk in ("0", "1", "2", "3", "all"):
        sites = range(4) if desk == "all" else [int(desk)]
        correct = [gold[e][i] == labels[e][i] for e in TEST for i in sites]
        compare(metrics[reader, desk], (reader, desk), n=len(correct), correct=sum(correct),
                accuracy=fmean(correct), calibration_accuracy=hit / 128,
                unperturbed_team=fmean(team(labels[e]) == team(gold[e]) for e in TEST))
    # P(truth, readout) for a single desk, with separate prevalence and row smoothing.
    joint = []
    for y in range(3):
        total = sum(counts[y, z] for z in range(3))
        prior = (total + 0.5) / (128 + 1.5)
        joint.append([prior * (counts[y, z] + 0.5) / (total + 1.5) for z in range(3)])
    return joint


def channels(unit_cost, grid):
    """Likelihood for each readout U,N,P, with binary questions N? and P?."""
    table = {}
    for units in range(1, grid + 1):
        odds = math.exp(units * unit_cost)
        for q, mapping in enumerate(((0, 1, 0), (0, 0, 1), (0, 1, 2))):
            for answer in ANSWERS[q]:
                table[units, q, answer] = tuple(
                    (odds if z == answer else 1) / (odds + len(ANSWERS[q]) - 1)
                    for z in mapping)
    return table


def independently_optimize(joint, channel, grid):
    """Exploit exchangeable desks. States are unordered bags of observed answers."""
    factors = {k: tuple(math.sumprod(row, likelihood) for row in joint)
               for k, likelihood in channel.items()}
    prior = tuple(map(sum, joint))

    def credit(history):
        # Inclusion-exclusion gives P(observations, action correct) for all actions.
        neutral = no_neg = no_pos = total = 1.0
        for i in range(4):
            u, n, p = factors[history[i]] if i < len(history) else prior
            neutral *= u
            no_neg *= u + p
            no_pos *= u + n
            total *= u + n + p
        return neutral, no_neg - neutral, no_pos - neutral, total - no_neg - no_pos + neutral

    def schedules(remaining, plan=()):
        if not remaining:
            yield plan
        elif len(plan) < 4:
            # Each multiset of (units, question) needs only one ordering.
            for n in range(1, remaining + 1):
                for q in range(3):
                    if not plan or (n, q) >= plan[-1]:
                        yield from schedules(remaining - n, plan + ((n, q),))

    def fixed_value(plan):
        outcomes = [[(n, q, r) for r in ANSWERS[q]] for n, q in plan]
        return math.fsum(max(credit(h)) for h in product(*outcomes))

    @cache
    def adaptive(remaining, history):
        value = max(credit(history))  # May stop at any prefix.
        if len(history) < 4:
            for n in range(1, remaining + 1):
                for q in range(3):
                    total = sum(adaptive(remaining - n, tuple(sorted(history + ((n, q, r),))))
                                for r in ANSWERS[q])
                    value = max(value, total)
        return value

    optimum = max(map(fixed_value, schedules(grid)))
    if grid == 16:
        return credit, {"fixed16": optimum}
    best = {"fixed": optimum, "sequential": adaptive(grid, ()),
            "silent": max(credit(())), "equal_ternary": fixed_value(((2, 2),) * 4),
            "single": max(fixed_value(((grid, q),)) for q in range(3))}
    adaptive.cache_clear()
    return credit, best


def replay(tag, leaves, audit, grid, channel, credit, optimum):
    reader, budget, method = tag
    # Prefix -> next public question, or action at a terminal node.
    questions, actions, plans = {}, {}, set()
    for row in leaves:
        steps = json.loads(row["path"])
        require(type(steps) is list and len(steps) <= 4, (tag, steps))
        used, plan, prefix = set(), [], ()
        for step in steps:
            require(type(step) is list and len(step) == 4 and all(type(x) is int for x in step),
                    (tag, step))
            i, n, q, r = step
            require(i in range(4) and i not in used and (n, q, r) in channel, (tag, steps))
            used.add(i)
            plan.append((i, n, q))
            require(questions.setdefault(prefix, plan[-1]) == plan[-1], (tag, "branch", prefix))
            prefix += (r,)
        require(prefix not in actions and row["action"] in ("0", "1", "2", "3"), (tag, prefix))
        actions[prefix] = row
        plans.add(tuple(plan))
    require(not actions.keys() & questions.keys(), (tag, "leaf with children"))
    if method != "sequential":
        require(len(plans) == 1, (tag, "variable fixed plan"))
        plan, = plans
        require(sum(n for _, n, _ in plan) == (0 if method == "silent" else grid), (tag, plan))
        if method == "single":
            require(len(plan) == 1, (tag, plan))
        if method == "equal_ternary":
            require(all((n, q) == (2, 2) for _, n, q in plan), (tag, plan))

    # Entries hold four action probabilities and expected queries and privacy cost.
    output = {x: [0.] * 6 for x in INPUTS}
    ratios, model = [], []

    def walk(prefix, history, prob):
        spent = sum(n for n, _, _ in history) * int(budget) / grid
        require(spent <= int(budget), (tag, "overspend", prefix))
        ratio = math.log(max(prob) / min(prob))
        require(abs(ratio - spent) < 2e-11, (tag, "prefix privacy", prefix))
        if prefix in actions:
            row = actions[prefix]
            compare(row, (tag, prefix), max_log_ratio=ratio)
            ratios.append(ratio)
            action = int(row["action"])
            weights = credit(history)
            require(abs(max(weights) - weights[action]) < 1e-13, (tag, "decoder", prefix))
            model.append(weights[action])
            for x, p in zip(INPUTS, prob):
                output[x][action] += p
                output[x][4] += p * len(history)
                output[x][5] += p * spent
            return prob
        require(prefix in questions, (tag, "missing branch", prefix))
        i, n, q = questions[prefix]
        children = []
        for r in ANSWERS[q]:
            likelihood = channel[n, q, r]
            child = [p * likelihood[x[i]] for x, p in zip(INPUTS, prob)]
            children.append(walk(prefix + (r,), history + ((n, q, r),), child))
        mass = list(map(math.fsum, zip(*children)))
        require(all(abs(m / p - 1) < 1e-12 for m, p in zip(mass, prob)),
                (tag, "prefix normalization", prefix))
        return mass

    walk((), (), [1.] * len(INPUTS))
    require(len(ratios) == len(leaves), (tag, "unreachable leaf"))
    require(abs(math.fsum(model) - optimum) < 2e-11, (tag, "optimality", sum(model), optimum))
    compare(audit, tag, grid=grid, leaves=len(leaves), max_log_ratio=max(ratios),
            calibration_model_credit=math.fsum(model))
    return output


def symmetrize(output):
    # All distinct arrangements of a multiset occur equally often in 24 permutations.
    groups = defaultdict(list)
    for x, values in output.items():
        groups[tuple(sorted(x))].append(values)
    means = {k: tuple(map(fmean, zip(*rows))) for k, rows in groups.items()}
    return {x: means[tuple(sorted(x))] for x in INPUTS}


def interval(deltas):
    # Two-sided Student test and interval, using the incomplete beta identity.
    d, df = fmean(deltas), len(deltas) - 1
    se = stdev(deltas) / math.sqrt(df + 1)
    if se < 1e-14:
        return (0., 0., 0., 1.) if abs(d) < 1e-12 else (d, d, d, 0.)
    x = betaincinv(df / 2, 0.5, 0.05)
    margin = se * math.sqrt(df * (1 / x - 1))
    p = betainc(df / 2, 0.5, df / (df + (d / se) ** 2))
    return d, d - margin, d + margin, p


def check_results(name, values):
    rows = indexed(name, ("reader", "B", "method"), values)
    family = {}
    for tag, episodes in values.items():
        reader, budget, method = tag
        fixed = values[reader, budget, "fixed"]
        d, lo, hi, p = interval([v[0] - f[0] for v, f in zip(episodes, fixed)])
        score, queries, cost = map(fmean, zip(*episodes))
        compare(rows[tag], (name, tag), n=len(TEST), accuracy=score, queries=queries,
                expected_cost=cost, diff=d, lo=lo, hi=hi, p=p)
        if reader in ("a", "b") and method == "sequential":
            family[tag] = p
        else:
            compare(rows[tag], (name, tag), holm="")
    require(len(family) == 12, name)
    for tag, p in family.items():
        adjusted = max(q * sum(z >= q for z in family.values()) for q in family.values() if q <= p)
        compare(rows[tag], (name, tag), holm=min(1., adjusted))


def main():
    gold = load_labels("cases.csv")
    metrics = indexed("readers.csv", ("reader", "desk"), product(READERS, (0, 1, 2, 3, "all")))
    pairs = indexed("paired.csv", ("reader", "B", "episode"), product(READERS, BUDGETS, TEST))
    tags = {(r, str(b), m) for r, b, m in product(READERS, BUDGETS, METHODS)}
    tags.update((r, "8", "fixed16") for r in READERS)
    audit = indexed("accounting.csv", ("reader", "B", "method"), tags)
    trees = defaultdict(list)
    for row in read("transcripts.csv"):
        trees[row["reader"], row["B"], row["method"]].append(row)
    require(trees.keys() == tags, ("transcript groups", trees.keys() ^ tags))
    raw, symmetric = {}, {}
    for reader in READERS:
        labels = gold if reader == "perfect" else load_labels(reader + ".csv")
        joint = calibration(gold, labels, metrics, reader)
        for b in BUDGETS:
            for grid in ((8, 16) if b == 8 else (8,)):
                channel = channels(b / grid, grid)
                credit, best = independently_optimize(joint, channel, grid)
                for method, optimum in best.items():
                    tag = reader, str(b), method
                    out = replay(tag, trees[tag], audit[tag], grid, channel, credit, optimum)
                    for dest, lookup in ((raw, out), (symmetric, symmetrize(out))):
                        dest[tag] = [(lookup[labels[e]][team(gold[e])], *lookup[labels[e]][4:])
                                     for e in TEST]
            for j, e in enumerate(TEST):
                key = reader, str(b), str(e)
                scores = {m: raw[reader, str(b), m][j][0] for m in METHODS}
                scores["fixed16"] = raw[reader, str(b), "fixed16"][j][0] if b == 8 else ""
                compare(pairs[key], key, truth=team(gold[e]), **scores)
    check_results("results.csv", raw)
    check_results("permutations.csv", symmetric)
    print(f"Verified {len(tags)} policies, {sum(map(len, trees.values()))} leaves on all 81 inputs,"
          f" {len(pairs)} paired rows, both result tables and both Holm families.")


if __name__ == "__main__":
    main()
