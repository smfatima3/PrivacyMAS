# Verification independent of the experiment implementations

These scripts use their own formulas and input assumptions. They import none of the experimental implementations. The symbolic, rational and numerical work was carried out with AI assistance, including separate Codex reviews. The checks do not constitute external peer review or a proof assistant formalization.

| Command from the root | Check |
|---|---|
| python referee/identities.py | Symbolic identities in the chord inequality, scalar minimization, group derivatives, posterior moments and Laplace degradation. |
| python referee/verify_exact.py | Outward rational enclosures for the critical budget and a feasible posterior policy against the entire fixed class at B = 4. |
| python referee/validate.py | Independent numerical calculations for subset mechanisms, team thresholds, binary accuracy, posterior bounds and selector ceilings. |
| python referee/continuous.py | Theorem 3. Bounds the continuous fixed class using more informative padded schedules, rational RR odds and 24,660 designs. Constructs a feasible sequential policy with downward-rounded odds. |
| python referee/crosscheck.py | Numerical replication of the scheduling comparison by integrating the 256 joint states and recursing on their masses. |

Corresponding text files record the outputs. The interval claims in the paper use rational comparisons. Floating-point search is a cross-check. The closed forms, assumptions, approximation directions, sharpness construction and restrictions on the observer are in the manuscript. For measured-site results see scheduling/check.py and field/verify.py. For the model panel see panel/verify.py.
