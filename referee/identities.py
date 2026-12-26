"""Symbolic checks of the scalar, subset and posterior calculations."""
from sympy import Rational as R, diff, exp, factor, integrate, sqrt, symbols


def equal(title, left, right):
    residual = factor(left-right).simplify()
    assert residual == 0, (title, residual)
    print("OK", title)


z, u = symbols("z u", positive=True)
D = z*z+z+1
f = u**3/(1+D*(u-1))
u0 = 3*(D-1)/(2*D)
K = 27*z**2*(z+1)**2/(4*D**3)
equal("chord slack", 1+D*(u-1)-u**3, (u-1)*(z-u)*(u+z+1))
equal("chord derivative", diff(f, u), 2*D*u**2*(u-u0)/(1+D*(u-1))**2)
equal("chord minimum", f.subs(u, u0), K)
equal("sharp limiting share", (u0-1)/(z-1), (z+2)/(2*D))
equal("critical sign calculation", z*diff(K,z)/(6*K),
      -(z-1)*(z+2)*(2*z+1)/(6*(z+1)*D))
t = symbols("t")
h = 3*sqrt(3)*(1-t*t)/(3+t*t)**R(3,2)
equal("hyperbolic substitution", K.subs(z,(1+t)/(1-t)), h*h)
dh = (1-t*t)*diff(h,t)/6
ddh = (1-t*t)*diff(dh,t)/6
equal("first derivative", dh, -sqrt(3)*t*(1-t*t)*(9-t*t)/(2*(3+t*t)**R(5,2)))
equal("curvature", ddh,
      -sqrt(3)*(1-t*t)*(27-126*t*t+35*t**4)/(12*(3+t*t)**R(7,2)))
equal("quadratic coefficient of K", (dh**2+h*ddh).subs(t,0), -R(1,12))

# The monotone likelihood and priority matrices shrink an input contrast twice.
a, L, x, k, r, U, V = symbols("a L x k r U V", positive=True)
p = a*x/(1-a+a*x)
b = r*p+(1-r)*(a*k-p)/(k-1)
lam = (U-V)/(U+(k-1)*V)*(k*r-1)/(k-1)
m = (U+(k-1)*V)/k
equal("inside weight", V+(U-V)*b/(a*k), m*(1+lam*(x/(1-a+a*x)-1)))
equal("outside weight", V+(U-V)*(1-b)/((1-a)*k), m*(1+lam*(1/(1-a+a*x)-1)))
P, Q, S, T = a+L*(1-a), (1-a)*(1-L), a*(1-L), 1-a+L*a
Z = (P*x+Q)/(S*x+T)
equal("determinant", P*T-Q*S, L)
equal("derivative of z cubed", x*diff(Z,x), (P-S*Z)*(T*Z-Q)/L)
J, M = 1-a+a*z, 1-a+a*z**3
H2 = J**3/M
equal("group curvature calculation, h'/h in z", diff(H2,z)/(2*H2),
      -3*a*(1-a)*(z*z-1)/(2*M*J))
# Square of -h' up to a constant. Its log derivative is twice G.
sq = (z*z-1)**2*J/M**3*((P-S*z**3)*(T*z**3-Q))**2/z**4
u1, v1 = a*z/J, a*z**3/M
G = (2/(z*z-1)+u1/2-9*v1/2-3*S*z**3/(P-S*z**3)
     +3*T*z**3/(T*z**3-Q))
equal("log derivative G", z*diff(sq,z)/(2*sq), G)
equal("slope in log z", z*diff(G,z),
      -4*z**2/(z*z-1)**2+u1*(1-u1)/2-27*v1*(1-v1)/2
      -9*P*S*z**3/(P-S*z**3)**2-9*Q*T*z**3/(T*z**3-Q)**2)

e, d, y, l, omega = symbols("e d y l omega", positive=True)
ker = e*exp(-e*l)/2
left = integrate(ker, (l, 0, y))
right = integrate(ker, (l, 0, 1-y))
equal("marginal density", left+right, 1-(exp(-e*y)+exp(-e*(1-y)))/2)
dev = integrate(l*ker, (l, 0, 1-y))-integrate(l*ker, (l, 0, y))
equal("posterior displacement numerator", dev,
      ((1+e*y)*exp(-e*y)-(1+e*(1-y))*exp(-e*(1-y)))/(2*e))
tail = integrate(ker, (l, 0, 1))
equal("left tail posterior mean", integrate(l*ker,(l,0,1))/tail, 1/e-1/(exp(e)-1))
equal("Laplace degradation kernel",
      ((e/d)**2+(1-(e/d)**2)/(1+(omega/e)**2))/(1+(omega/d)**2),
      1/(1+(omega/e)**2))
