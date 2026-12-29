"""Closed-form constants for Props B and C (Sections 4 and 5 of the paper), with a cross-check
against the quadrature in selberg_bound.py."""
import numpy as np, sys
sys.path.insert(0, '.')
import selberg_bound as sb

U = np.log(2)/2; L2P = np.log(2*np.pi); NM14 = sb.Nm(14.0); LOG14 = np.log(14.0)

def sig(W): return np.sin(W*U)/(W*U)
def ab(W): return sb.alpha_beta(W)

def G_closed(d, W):
    """closed-form upper bound of sum_{gamma>0} m^2 (alpha log gamma + beta), valid for d <= 1/7."""
    a, b = ab(W)
    c1 = 2*(np.sqrt(1+d)-1); c2 = 1+np.sqrt(1+d); l = np.log(c2/c1)
    main = (d/np.pi)*(2*a*l*l + 2*(b-a*L2P)*l + 4*a - 2*b*L2P)
    rest = c1*c1*(NM14*(a*LOG14+b) + 0.28*(2*l*(a*l+b) + a*(2*l+1)/4 + b/2))
    return main + rest

def kcoef(W):
    """M(d) <= d (k2 lam^2 + k1 lam + k0), lam = log(2/d), 0 < d <= 1/7."""
    a, b = ab(W); pre = 4*np.pi/(W*W*sig(W)**2)
    e0 = 2*np.log(1+1/28)           # l - lam in [0, e0]
    # main bracket (d/pi)[2a l^2 + 2(b - a L2P) l + 4a - 2b L2P]; b - a L2P < 0 -> use l >= lam
    assert b - a*L2P < 0
    m2 = 2*a/np.pi; m1 = (2*a*2*e0 + 2*(b-a*L2P))/np.pi; m0 = (2*a*e0*e0 + 4*a - 2*b*L2P)/np.pi
    # rest: c1^2 [NM14(a LOG14 + b) + 0.28(2a l^2 + 2b l + a l/2 + a/4 + b/2)], c1^2 <= d^2 <= d/7
    r2 = 0.28*2*a
    r1 = 0.28*(4*a*e0 + 2*b + a/2) if 0.28*(2*b + a/2) < 0 else 0.28*(4*a*e0 + 2*b + a/2)
    r1 = max(0.28*(4*a*e0 + a/2) + 0.28*2*b, 0.0) if b < 0 else 0.28*(4*a*e0 + 2*b + a/2)
    r0 = max(NM14*(a*LOG14+b) + 0.28*(2*a*e0*e0 + a*e0/2 + a/4 + b/2), 0.0)
    # when 2b<0 we used l>=lam for the 2b l term; dropping a negative total coefficient is an upper bound since lam>0
    return pre*(m2 + r2/7), pre*(m1 + r1/7), pre*(m0 + r0/7)

def M1_bound(W):
    """M(d) for 1/7 < d <= 1: m^2 = c2^2/t^2 on [14,inf) when t* <= 14, else min(...) <= c2^2/t^2 anyway."""
    a, b = ab(W); pre = 4*np.pi/(W*W*sig(W)**2)
    c2sq = (1+np.sqrt(2))**2
    F = lambda t: (a*np.log(t)+b)/(t*t)
    main = sb.integ(lambda t: F(t)*np.log(t/(2*np.pi))/(2*np.pi), 14.0, np.inf)
    tv = F(14.0)*LOG14 + sb.integ(lambda t: F(t)/t, 14.0, np.inf)   # F decreasing on [14, inf)
    return pre*c2sq*(main + F(14.0)*NM14 + 0.28*tv)

if __name__ == "__main__":
    Ws = np.linspace(1.5, 4.0, 26)
    k2s = [kcoef(W)[0] for W in Ws]
    W = Ws[int(np.argmin(k2s))]
    print("W minimising k2:", W)
    for W in [2.0, 2.4, W, 3.0]:
        a, b = ab(W)
        print(f"W={W:.2f} alpha={a:.4f} beta={b:.4f} s={sig(W):.4f} 1/2-beta/alpha={0.5-b/a:.3f} (need < log 14 = 2.639)")
        k2, k1, k0 = kcoef(W)
        print(f"   k2={k2:.4f} k1={k1:.4f} k0={k0:.4f}  M1={M1_bound(W):.4f}")
        for d in [1/7, 0.1, 1e-2, 1e-4, 1e-8]:
            pre = 4*np.pi/(W*W*sig(W)**2)
            gc = pre*G_closed(d, W); gq = pre*sb.G(d, W); lam = np.log(2/d)
            env = d*(k2*lam*lam + k1*lam + k0)
            print(f"   d={d:9.2e}  closed={gc:.5e}  quadrature={gq:.5e}  envelope={env:.5e}  env/closed={env/gc:.4f}")
