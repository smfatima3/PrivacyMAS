"""Independent standard-library replay from published terminal paths, no policy fitting."""
import csv
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def close(a, b):
    assert abs(float(a)-float(b)) < 1e-9, (a, b)

def loss(state):
    return (sum(i >= 2 for i in state), 0.1 + sum(i % 2 for i in state), 0.9)

def check():
    seen = set()
    obs = Counter()
    train = 0
    for row in read("pairs.csv"):
        assert row["first"] not in seen and row["second"] not in seen
        seen.update((row["first"], row["second"]))
        year, month, _ = map(int, row["first"].split("-"))
        if year < 1995:
            train += 1
            continue
        raw = list(row.values())[2:]
        x = tuple(2*(int(a) >= 10) + (int(b) >= 10)
                  for a, b in zip(raw[::2], raw[1::2]))
        obs[1+(month-1)//3, x] += 1
    assert train == 6379 and sum(obs.values()) == 5461
    actions = ("first", "second", "defer")
    trees = defaultdict(dict)
    branches = defaultdict(dict)
    for row in read("transcripts.csv"):
        b, q, name = int(row["B"]), int(row["quarter"]), row["policy"]
        k = b, q, name
        hist = ()
        units = 0
        visited = set()
        for site, spend, ask, reply in json.loads(row["steps"]):
            assert site not in visited and 0 <= site < 4 and ask in (0,1,2)
            assert 0 < spend <= 8 and reply in range(4 if ask==2 else 2)
            visited.add(site)
            units += spend
            step = (site, spend, ask)
            assert branches[k].setdefault(hist, step) == step
            hist += ((site, spend, ask, reply),)
        assert hist not in trees[k] and units <= 8
        trees[k][hist] = actions.index(row["answer"])
        close(units*b/8, row["max_log_ratio"])
    summaries = {(int(row["B"]),row["policy"]):row for row in read("results.csv")
                 if row["case"]=="weather"}
    for b in (1,2,4,8,12,16):
        for name in ("fixed","pilot_batch","interactive"):
            n = 0
            total = Counter()
            for q in range(1,5):
                k = b,q,name
                assert not (set(trees[k]) & set(branches[k]))
                for x in itertools.product(range(4), repeat=4):
                    costs = loss(x)
                    count = obs[q,x]
                    n += count
                    mass = 0.
                    for path, action in trees[k].items():
                        prob = 1.
                        for site, units, ask, reply in path:
                            truth = (x[site]//2, x[site]%2, x[site])[ask]
                            d = (2,2,4)[ask]
                            z = math.exp(units*b/8)
                            prob *= (z if reply==truth else 1)/(z+d-1)
                        mass += prob
                        weight = count*prob
                        total["regret"] += weight*(costs[action]-min(costs))
                        total["completed"] += weight*(costs[action] < 0.9)
                        total["optimal"] += weight*(costs[action]==min(costs))
                        total["dispatched"] += weight*(action!=2)
                        total["spent"] += weight*sum(r[1] for r in path)*b/8
                        total["queries"] += weight*len(path)
                    close(mass,1)
            assert n == 5461
            for metric, value in total.items():
                close(value/n, summaries[b,name][metric])
    print("Verified 18 policy/budget cells across four seasons and all 256 inputs.")

if __name__=="__main__":
    check()
