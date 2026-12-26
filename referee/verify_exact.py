"""Exact rational inequalities for two headline results. Python 3.10+.

No experimental code or stored solutions are inputs. All decisions use integer
or Fraction arithmetic. Decimal endpoints are rounded outwards for display.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt


def down(value, places=16):
    scale = 10**places
    return Q((value * scale) // 1, scale)


def up(value, places=16):
    return -down(-value, places)


def show(value, digits):
    n = value * 10**digits
    assert n.denominator == 1
    sign = "-" if n < 0 else ""
    a, b = divmod(abs(int(n)), 10**digits)
    return f"{sign}{a}.{b:0{digits}d}"


def display(pair, digits):
    l, u = pair
    return f"[{show(down(l, digits), digits)}, {show(up(u, digits), digits)}]"


@lru_cache(maxsize=None)
def decay(x):
    """Maclaurin polynomials of orders 36 and 37 enclose exp(-x).

    For x>=0 Lagrange's remainder has the sign of the next term.
    """
    assert 0 <= x <= 4
    term = total = Q(1)
    for i in range(1, 37):
        term *= -x / Q(i)
        total += term
    return down(total - term*x/37, 24), up(total, 24)


def hot(c):
    """Interval for h=sqrt(K) and sign of the cost derivative at c."""
    l, u = decay(c/3)
    a, b = 1/u, 1/l  # z
    assert a > 1
    def D(z):
        return z*z + z + 1
    # h(z) is strictly decreasing for z>1
    def K(z):
        return Q(27, 4)*z*z*(z+1)**2/D(z)**3
    def sqrt_lo(x):
        scale = 10**22
        return Q(isqrt((scale**2 * x) // 1), scale)
    h_lo, h_hi = sqrt_lo(K(b)), sqrt_lo(K(a)) + Q(1, 10**22)
    # -c h'/h = c (z-1)(z+2)(2z+1) / [6(z+1)D(z)]
    def num(z):
        return c*(z-1)*(z+2)*(2*z+1)
    raw_lo = num(a)/(6*(b+1)*D(b))
    raw_hi = num(b)/(6*(a+1)*D(a))
    d_lo = 1 - h_hi*(1+raw_hi)
    d_hi = 1 - h_lo*(1+raw_lo)
    assert d_lo > 0 or d_hi < 0
    return h_lo, h_hi, 1 if d_lo > 0 else -1


def critical():
    l, u = Q(1), Q(9)
    assert hot(l)[2] == -1 and hot(u)[2] == 1
    for _ in range(50):
        m = (l+u)/2
        if hot(m)[2] < 0:
            l = m
        else:
            u = m
    assert hot(l)[2] == -1 and hot(u)[2] == 1
    # Since h is decreasing, 1-h is increasing.
    budgets = l/(1-hot(u)[0]), u/(1-hot(l)[1])
    print("Critical pilot", display((l, u), 12))
    print("Critical budget", display(budgets, 12))
    assert Q("8.76661245") < budgets[0] < budgets[1] < Q("8.76661247")


def half_moments(e, y):
    """Bound f_e(y) and (1/2-M_e(y))^2 for 0 <= y <= 1/2."""
    a, b = e*y, e*(1-y)
    la, ua = decay(a)
    lb, ub = decay(b)
    flo, fhi = 1-(ua+ub)/2, 1-(la+lb)/2
    assert flo > 0
    # (1+a)exp(-a)-(1+b)exp(-b) is nonnegative on this half.
    nlo = max(Q(0), (1+a)*la-(1+b)*ub)
    nhi = (1+a)*ua-(1+b)*lb
    mlo = y+nlo/(2*e*fhi)
    mhi = y+nhi/(2*e*flo)
    assert 0 <= mlo <= mhi and mlo <= Q(1, 2)
    return (flo, fhi, down(max(Q(0), Q(1, 2)-mhi)**2),
            up((Q(1, 2)-mlo)**2))


def gain(e, cells):
    """Enclose Delta(e)=Var(E[X|Y]). The right half is a reflection."""
    el, eu = decay(e)
    prev = half_moments(e, Q(0))
    lower = (1-eu)/e * prev[2]  # both tails
    upper = (1-el)/e * prev[3]
    for j in range(1, cells+1):
        cur = half_moments(e, Q(j, 2*cells))
        # Density increases and squared deviation decreases on [0,1/2].
        lower += prev[0]*cur[2]/cells
        upper += cur[1]*prev[3]/cells
        prev = cur
    assert 0 <= lower <= upper <= Q(1, 12)
    return lower, upper


def posterior():
    # For 0<e<=1, Delta(e) <= e^2/144. Use monotonicity on [1,4].
    n, cells = 16, 48
    bound = Q(1, 144)
    for j in range(n, 4*n):
        bound = max(bound, gain(Q(j+1, n), cells)[1]/Q(j, n))
    print("Uniform gain per unit cost on (0,4] <=", show(up(bound, 11), 11))
    assert bound < Q("0.0105")
    # Priority weight 4/5, others 1/15. R0 is the silence risk.
    high, low = Q(4, 5)**2, Q(1, 15)**2
    R0 = (high+3*low)/12
    fixed_lower = R0 - (high+3*low)*bound
    print("B=4, all fixed vectors have risk >=", show(down(fixed_lower, 8), 8))
    for r, c in ((Q(1), Q("1.24")), (Q(4, 5), Q("1.075")),
                 (Q(4, 5), Q("1.24"))):
        l, u = decay(c)
        def weight(t):
            p = 1/(1+3*t)
            b = r*p+(1-r)*(1-p)/3
            return low + (high-low)*b
        gl, gu = gain(4-c, 128)
        risk = R0-weight(l)*gu, R0-weight(u)*gl
        assert risk[1] < fixed_lower
        print(f"r={r}, c={c}, one routed report", display(risk, 8),
              "guaranteed saving >=", show(down(fixed_lower-risk[1], 8), 8))


def auxiliary():
    for weights in ((15, 20, 30), (4, 3, 2), (1, 1, 1)):
        ratio = Q(sum(weights)**2, sum(j*j for j in weights))
        print("Three-release ratio", weights, ratio)
    f = [Q(5-j, 5) for j in range(1, 4)]
    assert sum(1/x for x in f) == Q(65, 12) and sum(f) == Q(9, 5)


if __name__ == "__main__":
    critical()
    posterior()
    auxiliary()
