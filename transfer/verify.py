"""Offline audit from published pairs, frozen paths and reader probabilities.

Run python verify.py after evaluation. During inference, --partial checks the
models already included in results.csv. Neither mode runs a model or fits a tree.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import stdtr, stdtrit


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "scheduling"
MODELS = ("small", "qwen", "phi")
BUDGETS = (1, 2, 4, 8, 12, 16)
METHODS = ("fixed", "pilot_batch", "interactive")
YEARS = range(1995, 2025)
SITES = range(4)
STATIONS = ("USW00014739", "USW00013874", "USW00024229", "USW00012960")
SOURCE_HASH = "59fe3d22f2702614c82a7d12151161bd3f5219accfa87c0d8f8166b99188ded0"
TARGET_HASH = "19b0d9d2025dd55ff716377303661030d24dd1f1514b3c9fce18584f764a666f"
TREE_HASH = "8906cadc6b4279dca73be1a7b3c89f7cda124f3dfac03649923a7f699b0a25ce"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(observed, expected, where, probability=False):
    # Tiny nonzero p-values should never pass as zero.
    if not math.isclose(float(observed), expected, rel_tol=2e-9,
                        abs_tol=0 if probability else 2e-11):
        raise ValueError(f"{where}: found {observed}, expected {expected}")


def rows(path, digest=None):
    text = path.read_text(encoding="utf-8-sig")
    if digest:
        require(hashlib.sha256(text.encode()).hexdigest() == digest, f"{path}: SHA-256 mismatch")
    return list(csv.DictReader(text.splitlines()))


def check_table(name, key_fields, expected):
    remaining = expected.copy()
    fields = key_fields.split()
    for row in rows(ROOT / name):
        key = tuple(row[k] for k in fields)
        where = f"{name} {key}"
        require(key in remaining, f"{where}: unexpected or duplicate row")
        target = remaining.pop(key)
        require(row.keys() == set(fields) | target.keys(), f"{where}: wrong columns")
        for k, value in target.items():
            if isinstance(value, (str, int, np.integer)):
                require(row[k] == str(value), f"{where} {k}: found {row[k]!r}, expected {value!r}")
            else:
                close(row[k], value, f"{where} {k}", k in ("p", "holm"))
    if remaining:
        raise ValueError(f"{name}: missing {len(remaining)} rows including {next(iter(remaining))}")


# Independent copy of the released prompt specification, including sentence order.
INTRO = """You are a local scheduling agent. Read only your site's private note. Identify when work can proceed. Respond with the single letter that exactly matches availability.
A = both days available
B = only Tuesday available
C = only Wednesday available
D = neither day available

Tuesday: available. Wednesday: closed.
Answer: B
Tuesday: cannot work. Wednesday: ready.
Answer: C
Tuesday: clear. Wednesday: open.
Answer: A
Tuesday: closed. Wednesday: closed.
Answer: D

"""
NOTES = (
    ("Boston", ("open, dry", "open, traces", "closed, rain", "closed, downpour")),
    ("Atlanta", ("available", "light drizzle, available", "rain prevents work", "too wet to operate")),
    ("Portland", ("full access", "access permitted despite mist", "no access due to rain", "no access, heavy rain")),
    ("Houston", ("dry; ready", "still ready", "rain delay; unavailable", "storm closure")),
)


def prompt_hash(model, site, a, b):
    city, words = NOTES[site]
    sentences = [f"Tuesday: {words[a]}.", f"Wednesday: {words[b]}."]
    if city == "Portland":
        sentences.reverse()
    body = INTRO + city + " site. " + " ".join(sentences) + "\nAnswer:"
    if model == "phi":
        prompt = f"<|user|>\n{body}<|end|>\n<|assistant|>\n"
    else:
        prompt = f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    return hashlib.sha256(prompt.encode()).hexdigest()


def reader(model):
    table = np.full((4, 4, 4), -1)
    for row in rows(ROOT / f"{model}.csv"):
        key = tuple(int(row[k]) for k in ("site", "day1", "day2"))
        where = f"{model} {key}"
        require(all(k in range(4) for k in key) and table[key] < 0, f"{where}: bad or duplicate key")
        require(row["prompt_sha256"] == prompt_hash(model, *key), f"{where}: prompt mismatch")
        probs = [float(row[k]) for k in "ABCD"]
        require(all(0 <= p <= 1 for p in probs) and abs(math.fsum(probs) - 1) < 1e-12,
                f"{where}: invalid probability vector")
        table[key] = probs.index(max(probs))
        require(int(row["prediction"]) == table[key], f"{where}: wrong argmax")
    require((table >= 0).all(), f"{model}: incomplete prompt grid")
    return table


def pairs(directory, digest):
    meta = json.loads((directory / "sources.json").read_text())
    require(meta["data_sha256"] == digest, f"{directory}: wrong data manifest")
    stations = list(meta["stations"]) if directory == SOURCE else STATIONS
    columns = [f"{s}_day{d}" for s in stations for d in (1, 2)]
    data = rows(directory / "pairs.csv", digest)
    require(len(data) == meta["total"], f"{directory}: wrong pair count")
    previous = date.min
    for row in data:
        first, second = date.fromisoformat(row["first"]), date.fromisoformat(row["second"])
        require(previous < first and second - first == timedelta(days=1)
                and first.year == second.year and first.timetuple().tm_yday % 2 == 1,
                f"{directory}: invalid pair at {first}")
        previous = second
        values = [int(row[k]) for k in columns]
        require(min(values) >= 0, f"{directory}: missing precipitation at {first}")
        yield first.year, (first.month + 2) // 3, values


def labels(raw):
    # Integer tenths of a millimeter. The two blocked flags form labels A..D.
    return 2 * (raw[..., 0::2] >= 10) + (raw[..., 1::2] >= 10)


def source_priors():
    counts = np.full((4, 4, 4, 4, 4), 0.5)
    for year, quarter, values in pairs(SOURCE, SOURCE_HASH):
        if year < YEARS.start:
            counts[quarter - 1][tuple(labels(np.asarray(values)))] += 1
    require(counts.sum() == 6379 + 0.5 * counts.size, "Wrong source calibration count")
    return counts / counts.sum(axis=(1, 2, 3, 4), keepdims=True)


def costs(states):
    # Integer tenths avoid ambiguity in comparing the three decisions.
    first = 10 * (states >= 2).sum(axis=-1)
    second = 1 + 10 * (states % 2).sum(axis=-1)
    return np.stack((first, second, np.full_like(first, 9)), axis=-1)


def policies():
    keys = set(product(BUDGETS, range(1, 5), METHODS))
    trees = defaultdict(list)
    for row in rows(SOURCE / "transcripts.csv", TREE_HASH):
        if row["policy"] in METHODS:
            trees[int(row["B"]), int(row["quarter"]), row["policy"]].append(row)
    require(trees.keys() == keys, "Incomplete frozen policy family")
    plans = {(int(r["B"]), int(r["quarter"]), r["policy"]): json.loads(r["plan"])
             for r in rows(SOURCE / "plans.csv") if r["policy"] in METHODS}
    priors = source_priors()
    states = np.moveaxis(np.indices((4,) * 4), 0, -1)
    loss = costs(states)
    answers = (states >= 2, states % 2, states)
    kernels = {}
    for key, leaves in trees.items():
        budget, quarter, method = key
        prior = priors[quarter - 1]
        plan = plans[key]
        nodes, terminals = {}, set()
        # Four state axes, then three action masses, expected spend and question count.
        out = np.zeros((4, 4, 4, 4, 5))
        for leaf in leaves:
            steps = json.loads(leaf["steps"])
            where = f"{key} path {steps}"
            history = ()
            visited = set()
            log_mass = np.zeros_like(prior)
            units = 0
            for site, n, query, reply in steps:
                size = 4 if query == 2 else 2
                require(site in SITES and site not in visited and query in (0, 1, 2)
                        and reply in range(size) and n in range(1, 9), f"{where}: invalid query")
                visited.add(site)
                step = [site, n, query]
                require(nodes.setdefault(history, step) == step, f"{where}: inconsistent prefix")
                history += (reply,)
                units += n
                epsilon = n * budget / 8
                mismatch = answers[query][..., site] != reply
                log_mass -= epsilon * mismatch + math.log1p((size - 1) * math.exp(-epsilon))
            require(history not in terminals and units <= 8, f"{where}: repeated leaf or overspend")
            terminals.add(history)
            if method != "interactive":
                # A pilot can select a different batch only through its first response.
                batch = plan
                if method == "pilot_batch":
                    port = (0, 2, 4)[plan[0][2]] + history[0]
                    batch = [plan[0]] + plan[1][str(port)]
                require(units == 8 and [s[:3] for s in steps] == batch, f"{where}: wrong batch")
            spend = budget * units / 8
            close(np.ptp(log_mass), spend, where)
            close(leaf["max_log_ratio"], spend, where)
            mass = np.exp(log_mass)
            action = ("first", "second", "defer").index(leaf["answer"])
            weights = prior * mass
            risk = (weights[..., None] * loss).sum(axis=(0, 1, 2, 3)) / weights.sum()
            close(risk[action], risk.min(), f"{where}: suboptimal frozen answer")
            out[..., action] += mass
            out[..., 3] += spend * mass
            out[..., 4] += len(steps) * mass
        require(not (terminals & nodes.keys()), f"{key}: terminal prefix")
        for prefix, (_, _, query) in nodes.items():
            for reply in range(4 if query == 2 else 2):
                child = prefix + (reply,)
                require(child in nodes or child in terminals, f"{key}: missing branch {child}")
        require(np.max(np.abs(out[..., :3].sum(axis=-1) - 1)) < 1e-12,
                f"{key}: action probabilities do not sum to one")
        kernels[key] = out
    return kernels


def paired(year_sums, baseline, sizes):
    """Paired t inference from cluster totals, retaining unequal year sizes."""
    differences = year_sums - baseline
    if np.max(abs(differences)) < 1e-10:
        return 0., 0., 0., 1.
    n, groups = sizes.sum(), len(sizes)
    mean = differences.sum() / n
    residuals = differences - sizes * mean
    se = math.sqrt(groups * np.var(residuals, ddof=1)) / n
    if se < 1e-12:
        return mean, mean, mean, 0.
    width = stdtrit(groups - 1, 0.975) * se
    p = 2 * stdtr(groups - 1, -abs(mean / se))
    return mean, mean - width, mean + width, p


def verify(models):
    kernels = policies()
    sample = [(yr, q, v) for yr, q, v in pairs(ROOT, TARGET_HASH) if yr in YEARS]
    years, quarters, raw = map(np.asarray, zip(*sample))
    sizes = np.bincount(years - YEARS.start)
    n = len(sample)
    require(n == 5467 and len(sizes) == len(YEARS) and min(sizes) > 0, "Wrong target split")
    truth = labels(raw)
    loss = costs(truth)
    excess = (loss - loss.min(axis=1, keepdims=True)) / 10
    bins = np.searchsorted([0, 9, 39], raw)
    local, annual, summary, contrasts = {}, {}, {}, {}
    totals = {}
    family = []
    for model in ("parser", *models):
        sent = truth.copy()
        if model != "parser":
            table = reader(model)
            for site in SITES:
                notes = bins[:, 2 * site:2 * site + 2]
                sent[:, site] = table[site][tuple(notes.T)]
                correct = int(np.count_nonzero(sent[:, site] == truth[:, site]))
                matches = sum(int(table[site, a, b] == 2 * (a >= 2) + (b >= 2))
                              for a, b in product(range(4), repeat=2))
                local[model, str(site)] = dict(lookup_correct=matches, n=n, correct=correct,
                                              observed_types=len(set(map(tuple, notes))),
                                              accuracy=correct / n)
        for budget, method in product(BUDGETS, METHODS):
            key = model, str(budget), method
            lookup = np.stack([kernels[budget, q, method] for q in range(1, 5)])
            values = lookup[(quarters - 1, *sent.T)]
            actions = values[:, :3]
            regret = (actions * excess).sum(axis=1)
            optimal = actions[excess == 0]
            totals[key] = np.bincount(years - YEARS.start, weights=regret)
            optimal_sums = np.bincount(years - YEARS.start, weights=optimal)
            for i, yr in enumerate(YEARS):
                annual[key + (str(yr),)] = dict(n=sizes[i], regret=totals[key][i] / sizes[i],
                                                optimal=optimal_sums[i] / sizes[i])
            diff, lo, hi, p = paired(totals[key], totals[model, str(budget), "fixed"], sizes)
            summary[key] = dict(n=n, regret=regret.mean(), optimal=optimal.mean(),
                                spend=values[:, 3].mean(), questions=values[:, 4].mean(),
                                diff=diff, lo=lo, hi=hi, p=p, holm="")
            if method == "interactive" and model in ("qwen", "phi"):
                family.append(key)
            if model != "parser":
                delta = paired(totals[key], totals["parser", str(budget), method], sizes)
                contrasts[key] = dict(zip(("vs_parser", "lo", "hi", "p"), delta))

    # Holm step-down adjustment only for the two main readers vs fixed.
    family.sort(key=lambda k: summary[k]["p"])
    scaled = [summary[k]["p"] * (len(family) - j) for j, k in enumerate(family)]
    for k, value in zip(family, np.maximum.accumulate(scaled)):
        summary[k]["holm"] = min(1., value)
    check_table("readers.csv", "model site", local)
    check_table("annual.csv", "model B method year", annual)
    check_table("vs_parser.csv", "model B method", contrasts)
    check_table("results.csv", "model B method", summary)
    print(f"Verified {len(kernels)} trees, {64 * len(models)} prompts, {n} pairs, "
          f"{len(summary)} overall and {len(annual)} annual rows, "
          f"{len(contrasts)} parser contrasts, {len(family)} Holm tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="audit the evaluated subset")
    models = MODELS
    if parser.parse_args().partial:
        reported = {r["model"] for r in rows(ROOT / "results.csv")}
        models = tuple(m for m in MODELS if m in reported)
        require("small" in models, "Partial verification requires at least the small reader")
        print("Partial audit of parser and " + ", ".join(models))
    verify(models)
