# Checking the proofs and numerical bounds

The scripts here use their own formulas and import none of the experiment implementations. They were prepared with AI assistance. The [extension](../paper/PrivacyMAS.pdf) is unreviewed. See the [open review guide](../REVIEW.md) to [share a finding](https://github.com/smfatima3/PrivacyMAS/issues/new?template=proof-review.yml) on any claim.

## A small check of Theorem 3

From the repository root, run the following command with Python assertions enabled. It uses only the standard library.

```sh
python referee/witness.py
```

[Theorem 3](../paper/applications.tex) assumes four sites, two days and eight independent block bits, each with probability 1/4 of a block. The public context is fixed. Each site can answer at most one question by randomized response using fresh independent randomness. Every path may spend at most 8.

The [witness](witness.py) specifies one decision tree. Each level queries the next unused site. The first argument gives the maximum charge. Nodes `A` and `B` ask about the first or second day, respectively, with children ordered clear then blocked. Node `C` asks about both days, with children ordered 00, 01, 10, 11. These branches follow the *reported* bits. Leaves 0, 1 and 2 choose the first day, the second day or deferral.

For charge $t$, the script checks that the chosen odds $z$ lie between 1 and the degree-20 Taylor sum for $e^t$. The omitted terms are positive. A randomized response with $D$ possible symbols copies the truth with probability $p(z)=(z-1)/(z+D-1)$ and otherwise draws uniformly. To implement the lower odds from an exact charge-$t$ response, keep the received symbol with probability $p(z)/p(e^t)$ and otherwise draw a fresh uniform symbol. This step uses only the reply and independent randomness.

The script averages over all replies for each of the 256 true states. Choosing a day costs its number of blocked sites plus 0.1 for day two. Deferral costs 0.9. Regret subtracts the best action’s cost for that true state. The exact rational comparison gives **expected regret below 0.17117**, or **0.1711627054** rounded to ten places.

This calculation establishes feasibility of the sequential upper bound. It uses coarser odds than the search in [continuous.py](continuous.py), so the values differ slightly. The [scheduling proof](../paper/scheduling.tex) separately addresses the fixed lower bound. The [station replay](../scheduling/) evaluates a different population. The tree makes no claim of optimality or performance on those observations.

## Further checks

Use Python 3.13 with assertions enabled. For the full set, install dependencies in a virtual environment with `python -m pip install -r requirements.txt` from the repository root. The first two commands below also run with the standard library alone.

| Command from the root | What to check |
| --- | --- |
| `python referee/continuous.py` | [Rational bounds](continuous.txt) for Theorem 3. Enumerates 24,660 relaxed fixed designs and searches for a feasible sequential policy using lower odds. |
| `python referee/verify_exact.py` | [Rational enclosures](verify_exact.txt) for the critical budget and the posterior routing comparison at budget 4. |
| `python referee/identities.py` | [Symbolic identities](identities.txt) for the chord inequality, scalar minimization, group derivatives, posterior moments and Laplace degradation. |
| `python referee/validate.py` | [Numerical calculations](validate.txt) for subset mechanisms, team thresholds, binary accuracy, posterior bounds and selector ceilings. |
| `python referee/crosscheck.py` | [Floating-point replication](crosscheck.txt) of the scheduling comparison using the full joint state distribution. |

The interval claims rely on rational inequalities. For empirical comparisons, see the [station checks](../scheduling/check.py), [monitoring checks](../field/verify.py) and [model panel checks](../panel/verify.py).
