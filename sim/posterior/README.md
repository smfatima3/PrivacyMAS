# A separate estimator can change the answer

## Reproduce

Use the same Python environment as the parent directory. Keep these files under that directory, since the simulation imports its data generator and posterior-mean calculation.

~~~sh
python posterior.py
python simulate_posterior.py
~~~

The first script computes deterministic bounds.csv. The second creates policy_seeds.csv and policy_check.csv. The two posterior-control columns in the parent experiment apply a posterior estimator to allocations optimized for the linear estimator. Here both fixed and adaptive policies are reoptimized for posterior MSE and can suppress reports. This distinction matters. A mechanism that queries only the predicted priority is routing work, even when the team loss depends on every agent's ideal.

## Assumptions

As in the primary four-agent experiment, W = 0.8, w = (1-W)/3, and X_i are iid uniform on [0,1] independent of private G, future public J and feedback H. The only pre-report feedback is one all-pairs c-local-DP channel on G. All report costs are chosen before seeing reports and J. Positive-cost reports are independent Laplace releases with sensitivity one. A zero cost omits the coordinate entirely. These constraints exclude arbitrary interactive requerying or feedback that inspects the X_i. The numerical optimum is specific to this prior and channel class.

For a report at cost e>0 let eta(e) be the expected posterior variance of one ideal given that report. Set eta(0)=1/12, using the prior mean 1/2 for unobserved agents. With posterior means in the decision, conditional expected excess loss given H is

    sum_i m_i(H) eta(e_i),    m_i(H) = E[w_i(J)^2 | H].

Independence implies the centered posterior errors are uncorrelated and identically distributed at equal e, so all cross terms vanish. The best conditional value under a cap on sum e_i is a concave symmetric function of m, as an infimum of linear forms with a permutation-invariant feasible set.

## Why subset channels suffice

For one feedback output h, write v_i = P(h|G=i)/P(h). The prior on G is uniform. Thus sum_i v_i = k, and max v <= exp(c) min v. The m_i above are affine functions of v. In detail,

    m_i = w^2 + (W^2-w^2) [r v_i/k + (1-r)(k-v_i)/(k(k-1))].

For c>0 a vertex of the feasible polytope must attain the ratio constraint, since otherwise it is interior relative to the sum constraint. If an intermediate entry occurs, scale all the minimum and maximum entries together and offset the sum change by moving one intermediate entry. Sufficiently small changes in either direction remain feasible, excluding a vertex. All vertices therefore have two levels. A concave minimum occurs at some vertex, and symmetry gives equal value at all its permutations. Averaging those permutations restores the uniform prior and is implemented by releasing a subset of size s with probabilities proportional to exp(c) when it contains G and one otherwise. It suffices to search s = 1, 2, 3 and include c = 0 (no feedback). The same conclusion applies to integer report budgets.

## Grid optimization and continuous brackets

For spacing h, F_j(t) is the smallest sum of eta over j exchangeable agents with t integer units of privacy cost. The recurrence is

    F_1(t)=eta(th)
    F_j(t)=min_{0<=d<=t} [eta(dh)+F_{j-1}(t-d)].

The script scans every feasible c/h, subset size s, and number of units d assigned to the selected group. For T=B/h and t=T-c/h, it minimizes

    m_high F_s(d) + m_low F_{k-s}(t-d).

At c=0 the optimum equals [(W^2+(k-1)w^2)/k] F_k(T). This includes all sparse allocations and permits unequal allocations within groups. It needs neither convexity of eta nor an assumption that all active agents receive equal budgets. Rounding only occurs through the explicit grid. Pointwise ties within 1e-14 in the outer scan leave the incumbent. The smaller step 0.005 refines the 0.01 grid. Both are recorded. The four eps columns are per-agent costs, with the first s assigned to the reported subset. For s=0 all are fixed-order costs.

To bracket a continuous optimum using the same solver, observe that eta is nonincreasing. For e2>e1>0 a release with cost e1 can be simulated from one with e2 by adding independent noise equal to zero with probability (e1/e2)^2, and Laplace of scale 1/e1 otherwise. Multiplying the two characteristic functions proves this identity. Omitting the coordinate is also a postprocessing. Consequently higher costs weakly improve posterior risk.

Sort an optimal conditional allocation with larger costs on higher coefficients. Such sorting never raises the objective by the two-coordinate exchange argument. At r >= 1/k, raising c places more of the fixed total coefficient mass on the selected agents, by increasing the inclusion probability of the true priority. For these sorted allocations the resulting risk cannot rise. Round c and each e_i upward to grid points. This preserves sorted order and cannot worsen risk. Because B/h is integral, rounding k+1 numbers with sum at most B produces a total at most B + kh. With no feedback the analogous allowance is B + (k-1)h. Any remaining units can be spent without increasing risk. Hence the grid optima at the enlarged budgets are lower endpoints, and the feasible grid optima at B are upper endpoints. These inequalities concern ideal arithmetic. The output reports floating-point approximations.

## Computing eta

For e>0, y in [0,1], let a=ey, b=e(1-y), f(y)=1-(exp(-a)+exp(-b))/2. This is the output density in the interior. Its posterior mean is

    m(y) = y + [(1+a)exp(-a) - (1+b)exp(-b)]/[2 e f(y)].

Outside the interval the posterior is constant on each side, with means m(0)=1/e-1/(exp(e)-1) and m(1)=1-m(0). The total tail mass is (1-exp(-e))/e. Subtract the variance of the posterior mean from 1/12. The tails are integrated analytically. The script integrates g(y)=f(y)(m(y)-1/2)^2 on [0,1] by 64-point Gauss-Legendre quadrature. It also repeats with 32 nodes. The largest observed change on the two grids is below 1.86e-13.

An independent quadrature bound follows in exact arithmetic. All positive evaluated e are between 0.005 and 32.02. Map the Bernstein ellipse of parameter rho=1.33 to [0,1], setting d=(rho+1/rho-2)/4 < 0.02047. On and inside the ellipse the real part of y lies in [-d,1+d]. The sum of absolute values of the two exponentials is at most exp(ed)+exp(-e(1+d)) by convexity in Re y. By convexity in e the maximum occurs at an endpoint of its range, giving a bound less than 1.995014. Hence |f|>0.00249. Write A=f(m-1/2). An analytic continuation for A is

    (e/2) [ integral_0^y (x-1/2) exp(-e(y-x)) dx
             + integral_y^1 (x-1/2) exp(-e(x-y)) dx ].

On the two straight segments, |x-1/2|<=0.521, their total length is below 1.041, and the exponentials have modulus at most exp(ed)<1.927. Thus |A|<17, and the analytic integrand g=A^2/f has modulus below M=200000. The degree-127 Chebyshev truncation has uniform error at most 2M rho^(-127)/(rho-1), by summing the geometric coefficient bound 2M rho^(-n) obtained by contour deformation of the cosine coefficients. The positive 64-point rule integrates degree 127 exactly with weights summing to one. Applying the uniform error to both the integral and the rule bounds the quadrature discrepancy by 4M rho^(-127)/(rho-1)<4.53e-10. The team risk uses a sum of coefficients below one. This is a bound on truncation only and does not certify floating-point roundoff.

## Independent simulation of the selected schedules

The script replays every finest-grid schedule with the parent script's common random numbers and data law. For the reported designs positive feedback selects a singleton. Its recipient is placed first and all subsequent indices follow cyclic order. An omitted agent contributes 1/2. The output gives the 40-seed mean for each schedule and pointwise two-sided paired 95% Student intervals for adaptive minus fixed. This is an exploratory check, outside the parent's 44-test family. It reuses the parent's synthetic draws. It is not a new independent sample or a new significance test.

At B=8 and r=1 the grid-optimal fixed policy uses two reports costing four each. The adaptive policy pays 2.82 to select one agent and gives that agent 5.18. Their numerical risk brackets are [0.04178108,0.04180454] and [0.02792064,0.02800016]. At B=2 the optimal grid designs coincide. At B=2.5 a small deterministic gain is unresolved in the paired simulation. Avoid extrapolating any threshold beyond the assumed prior and message class.
