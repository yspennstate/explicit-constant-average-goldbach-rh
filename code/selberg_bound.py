"""Proposition 4.1 of the paper ("Prop B" below): explicit bound M(delta), RH assumed.

  int_X^{2X} (psi((1+d)x)-psi(x)-dx)^2 dx <= (sqrt(M(d)) X + X^{-3/2})^2,  X >= 2, 0 < d <= 1,
  M(d) = min_W 4 pi/(W^2 s(W)^2) * G_W(d),  s(W) = sin(WU)/(WU), U = log(2)/2, 0 < W <= min(pi/U, 14),
  G_W(d) >= sum_{gamma>0} m(gamma)^2 (alpha log gamma + beta),  m(t)^2 = min(c1^2, c2^2/t^2),
  c1 = 2(sqrt(1+d)-1), c2 = 1+sqrt(1+d);  alpha = 2W^2/pi + 1.12 W,
  beta = -(2W^2/pi) log(2 pi) + 0.16 W^2 + 2 Nm(14) W (= 0.8640 W) + 4W^3/(14 pi).
The zero sum is bounded by Stieltjes integration against N(t) = Nm(t) + 0.28 theta log t (t > 2pi),
N(14) = 0:  sum F(gamma) <= int_14^inf F dNm + F(14) Nm(14) + 0.28 int_14^inf |F'| log t dt.
All integrals are smooth and non-oscillating; evaluated by Gauss-Legendre after t = e^y.
"""
import numpy as np

AQ = 0.28
T0 = 14.0
L2P = np.log(2*np.pi)
U = np.log(2)/2

def Nm(t):
    return t/(2*np.pi)*np.log(t/(2*np.pi)) - t/(2*np.pi) + 7/8

gx, gw = np.polynomial.legendre.leggauss(200)

def integ(f, a, b):
    """int_a^b f(t) dt, a < b <= inf, via t = e^y (y up to log a + 80 for inf)."""
    ya = np.log(a)
    yb = np.log(b) if np.isfinite(b) else ya + 80.0
    # split into pieces of length 2 in y for accuracy
    n = max(1, int(np.ceil((yb-ya)/2.0)))
    edges = np.linspace(ya, yb, n+1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        y = (hi-lo)/2*gx + (hi+lo)/2
        t = np.exp(y)
        tot += np.sum((hi-lo)/2*gw*f(t)*t)
    return tot

def alpha_beta(W):
    a = 2*W*W/np.pi + 4*AQ*W
    b = -(2*W*W/np.pi)*L2P + 0.16*W*W + 2*Nm(T0)*W + 4*W**3/(14*np.pi)
    return a, b

def G(d, W, mfun=None):
    """Upper bound for sum_{gamma>0} m(gamma)^2 (alpha log gamma + beta)."""
    a, b = alpha_beta(W)
    if mfun is None:
        c1 = 2*(np.sqrt(1+d)-1); c2 = 1+np.sqrt(1+d)
        ts = c2/c1
        m2 = lambda t: np.minimum(c1*c1, c2*c2/(t*t))
    else:
        m2, ts = mfun
    F = lambda t: m2(t)*(a*np.log(t)+b)
    assert F(np.array([T0]))[0] > 0
    dens = lambda t: F(t)*np.log(t/(2*np.pi))/(2*np.pi)
    pts = [T0] + ([ts] if ts > T0 else []) + [np.inf]
    main = sum(integ(dens, p, q) for p, q in zip(pts[:-1], pts[1:]))
    # total variation term: F increasing on [14, ts], decreasing after (checked numerically below)
    tq = np.exp(np.linspace(np.log(T0), np.log(T0)+60, 200001))
    Fv = F(tq)
    dF = np.diff(Fv)
    # exact-ish int |F'| log t: sum |dF| * log(t_right) is an upper bound on each monotone piece
    tv = np.sum(np.abs(dF)*np.log(tq[1:])) + Fv[-1]*np.log(tq[-1]) + integ(lambda t: F(t)/t, tq[-1], np.inf)
    return main + F(np.array([T0]))[0]*Nm(T0) + AQ*tv

def M(d, Ws=None):
    if Ws is None:
        Ws = np.linspace(1.0, min(np.pi/U, 14.0)*0.999, 60)
    vals = [(4*np.pi/(W*W*(np.sin(W*U)/(W*U))**2)*G(d, W), W) for W in Ws]
    return min(vals)

if __name__ == "__main__":
    # Cramer analogue (a_rho = 1/rho, m(t) = 1/t) for comparison with Brent-Platt-Trudgian B <= 0.8603
    mA = (lambda t: 1/(t*t), 0.0)
    vA = min((4*np.pi/(W*W*(np.sin(W*U)/(W*U))**2)*G(0, W, mA), W) for W in np.linspace(1, 9, 81))
    print(f"Cramer via Gallagher: int_X^2X |sum x^rho/rho|^2 <= {vA[0]:.4f} X^2 (W={vA[1]:.2f}); BPT: 0.8603")
    print(" d          M(d)        W     M/(d (log(1/d)+1)^2)   M/(d log^2(1/d))")
    for d in [1.0, 0.5, 0.2, 0.1, 0.05, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-13]:
        v, W = M(d)
        L = np.log(1/d)
        r2 = v/(d*L*L) if d < 1 else float('nan')
        print(f"{d:8.1e}  {v:11.4e}  {W:5.2f}   {v/(d*(L+1)**2):9.4f}            {r2:9.4f}", flush=True)
