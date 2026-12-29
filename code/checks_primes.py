"""Direct numerical checks from the primes (no zeros used).
(1) Prop B: int_X^{2X} (psi((1+d)x)-psi(x)-dx)^2 dx versus the bound M(d) X^2 (M from selberg_bound.py table).
(2) F(N) = sum_{m+m'<=N} (Lambda(m)-1)(Lambda(m')-1) = E(N) of Goldston-Suriajaya Thm 1, compared with N log^3 N.
(3) H(x)/x^2 and Prop A bound.
"""
import numpy as np, sys
NMAX = 2_200_000
# von Mangoldt
lam = np.zeros(NMAX+1)
sieve = np.ones(NMAX+1, bool); sieve[:2] = False
for p in range(2, int(NMAX**0.5)+1):
    if sieve[p]: sieve[p*p::p] = False
for p in np.nonzero(sieve)[0]:
    lp = np.log(p); q = p
    while q <= NMAX:
        lam[q] = lp; q *= p
psi_int = np.cumsum(lam)          # psi(n) for integer n
def psi(x):
    return psi_int[np.floor(x).astype(np.int64)]

Mtab = {0.5: 8.1062, 0.1: 6.2022, 0.01: 2.1443, 0.001: 0.48716}
print("(1) Prop B check: ratio = integral / (M(d) X^2)  [must be <= 1]")
for X in [1e3, 1e4, 1e5, 5e5, 1e6]:
    n = int(min(4e6, 200*X)); xs = np.linspace(X, 2*X, n)
    for d, Md in Mtab.items():
        if 2*X*(1+d) > NMAX: continue
        D = psi((1+d)*xs) - psi(xs) - d*xs
        I = np.trapezoid(D*D, xs)
        print(f"  X={X:8.0e} d={d:6.3f}  int/X^2={I/X**2:.4e}  M={Md:.4e}  ratio={I/(Md*X*X):.3f}")
print("(3) Cramer: int_X^{2X}(psi-x)^2 / X^2  (BPT limsup bound 0.8603; Prop A all-X bound (sqrt(B)+log(2pi)/sqrt X)^2)")
for X in [10, 100, 1e3, 1e4, 1e5, 1e6]:
    n = int(min(4e6, 400*X)); xs = np.linspace(X, 2*X, n)
    D = psi(xs) - xs
    I = np.trapezoid(D*D, xs)
    bd = (np.sqrt(0.8603) + np.log(2*np.pi)/np.sqrt(X))**2
    print(f"  X={X:8.0e}  I/X^2={I/X**2:.4f}  bound={bd:.4f}")
print("(2) F(N) = E(N):")
N = 2_000_000
a = lam[:N+1].copy(); a[1:] -= 1.0; a[0] = 0.0
L = 1 << int(np.ceil(np.log2(2*N+2)))
fa = np.fft.rfft(a, L)
conv = np.fft.irfft(fa*fa, L)[:N+1]
F = np.cumsum(conv)
for n in [10**3, 10**4, 10**5, 3*10**5, 10**6, 2*10**6]:
    v = F[n]; ln = np.log(n)
    print(f"  N={n:8d}  F(N)={v:14.1f}  F/(N log^3 N)={v/(n*ln**3):+.5f}  F/(N log N)={v/(n*ln):+.4f}")
# running max of |F(N)|/(N log^3 N) over N in [100, 2e6]
ns = np.arange(100, N+1); r = np.abs(F[100:])/(ns*np.log(ns)**3)
print(f"  max_{{100<=N<=2e6}} |F(N)|/(N log^3 N) = {r.max():.5f} at N={ns[r.argmax()]}")
r1 = np.abs(F[100:])/(ns*np.log(ns))
print(f"  max_{{100<=N<=2e6}} |F(N)|/(N log N) = {r1.max():.4f} at N={ns[r1.argmax()]}")
