"""Evaluate one feasible policy for the sequential side of Theorem 3.

Uses only Python's standard library. No policy search or data files are needed.
"""

from fractions import Fraction as F
from itertools import product
from math import factorial, prod


# Odds of a truthful reply relative to each individual alternative.
ODDS = {t: F(n, 1000) for t, n in enumerate((2718, 7389, 20085, 54598), 1)}


def A(t, clear, blocked):
    return 0, t, (clear, blocked)


def B(t, clear, blocked):
    return 1, t, (clear, blocked)


def C(t, both_clear, second_blocked, first_blocked, both_blocked):
    return 2, t, (both_clear, second_blocked, first_blocked, both_blocked)


# Each level queries the next site. Leaves choose day one (0), day two (1)
# or deferral (2). Children correspond to reported symbols in ascending order.
TREE = C(
    3,
    C(3, A(2, 0, 1), A(2, 0, 2), B(2, 1, 2), A(1, A(1, 0, 2), 2)),
    A(1, A(4, 0, 2), A(2, A(2, 0, 2), 2)),
    B(2, B(3, 1, 2), 2),
    A(2, A(1, A(2, 0, 2), 2), 2),
)


def regret(node, state, loss, site=0, remaining=8):
    """Average over all continuations given the four sites' true states."""
    if isinstance(node, int):
        assert node in (0, 1, 2)
        return loss[node] - min(loss)
    question, charge, children = node
    assert site < 4 and 0 < charge <= remaining
    assert len(children) == (2, 2, 4)[question]
    x = state[site]
    truth = (x // 2, x % 2, x)[question]
    odds = ODDS[charge]
    weighted = sum(
        (odds if reply == truth else 1)
        * regret(child, state, loss, site + 1, remaining - charge)
        for reply, child in enumerate(children)
    )
    return weighted / (odds + len(children) - 1)


def expected_regret():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    for charge, odds in ODDS.items():
        # Every omitted term in the exponential series is positive.
        assert 1 < odds < sum(F(charge**j, factorial(j)) for j in range(21))

    risk = F(0)
    total_mass = F(0)
    for state in product(range(4), repeat=4):
        # Encode a site's two independent Bernoulli(1/4) bits as 2*first + second.
        mass = F(prod((9, 3, 3, 1)[x] for x in state), 16**4)
        loss = (
            sum(x // 2 for x in state),
            F(1, 10) + sum(x % 2 for x in state),
            F(9, 10),
        )
        total_mass += mass
        risk += mass * regret(TREE, state, loss)
    assert total_mass == 1
    assert risk < F("0.17117")
    return risk


if __name__ == "__main__":
    risk = expected_regret()
    print(f"Exact expected regret = {risk}")
    print(f"Expected regret rounded to ten places = {float(risk):.10f}")
