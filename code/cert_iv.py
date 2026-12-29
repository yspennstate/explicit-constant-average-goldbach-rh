"""cert_iv.py

Certified arithmetic for the constant in the theorem of paper/main.tex:

    Assume the Riemann hypothesis. Then |F(N)| <= C N log^3 N for every integer N >= 2,
    F(N) = sum_{m, m' >= 1, m + m' <= N} Lambda_0(m) Lambda_0(m'),  Lambda_0 = Lambda - 1,

with C = 338 (the value of CT below).

What is certified. Every number that the proof uses is enclosed in an interval with
rational endpoints, and every inequality between numbers that the proof uses is decided on
those enclosures: the side conditions and the envelope of Proposition B, the constants of
Corollary A and Proposition C, the closed forms of the assembly, the case N <= 1.3e5, the
cells that cover log(1.3e5) <= log N <= 2000, and the tail log N >= 2000. The derivations of
the formulas (the analysis in the paper) are not checked here; this file checks arithmetic.

Arithmetic. Only the Python standard library is used. A real number is enclosed in
[a 2^-P, b 2^-P] with integers a <= b and P = 256. Sums are exact. Products, quotients and
square roots are rounded outward, the left endpoint down and the right endpoint up, in exact
integer arithmetic. exp, log, sin, cos, pi, log 2 and Euler's constant come from series with
explicit remainder bounds, evaluated in the same arithmetic. No floating point number enters
a certified quantity. Floats appear only in the self-test and in the timing.

Inputs taken from the literature, as exact decimals:
  B <= 0.8603                      Brent-Platt-Trudgian, Corollary 2 (on RH);
  |N(T) - N_m(T)| <= 0.28 log T    Brent-Platt-Trudgian, Corollary 1, T > 2 pi;  N(14) = 0;
  psi(x) < 1.03883 x for x > 0     Rosser-Schoenfeld, Theorem 12.
Choices made in the paper: W = 2.3, phi = 1.16556, h_1 = 10, N_1 = 130000, and the stated
coefficients (k2, k1, k0) of Proposition B.

Usage:  cert_iv.py [--quick]      (--quick skips the cells; the log then says so)
The output is printed and also written to cert_iv.log beside this file.
"""
import math
import os
import sys
import time
from fractions import Fraction as Fr
from math import comb, isqrt

P = 256
ONE = 1 << P
CT = 338                     # the constant of the theorem
QUICK = "--quick" in sys.argv

LOG_LINES = []


def out(s=""):
    LOG_LINES.append(s)
    print(s, flush=True)


# --------------------------------------------------------------------------------------
# interval arithmetic
# --------------------------------------------------------------------------------------
class Iv:
    """The interval [a 2^-P, b 2^-P], a <= b integers."""
    __slots__ = ("a", "b")

    def __init__(self, a, b):
        if a > b:
            raise ArithmeticError("empty interval")
        self.a = a
        self.b = b

    @staticmethod
    def of(x):
        if isinstance(x, Iv):
            return x
        if isinstance(x, bool):
            raise TypeError("bool is not a number here")
        if isinstance(x, int):
            return Iv(x << P, x << P)
        if isinstance(x, Fr):
            n = x.numerator << P
            d = x.denominator
            lo = n // d
            return Iv(lo, lo if lo * d == n else lo + 1)
        raise TypeError("only int, Fraction or Iv may enter a certified quantity: %r" % (x,))

    def __neg__(self):
        return Iv(-self.b, -self.a)

    def __add__(self, o):
        o = Iv.of(o)
        return Iv(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __sub__(self, o):
        o = Iv.of(o)
        return Iv(self.a - o.b, self.b - o.a)

    def __rsub__(self, o):
        o = Iv.of(o)
        return Iv(o.a - self.b, o.b - self.a)

    def __mul__(self, o):
        if isinstance(o, int) and not isinstance(o, bool):
            return Iv(self.a * o, self.b * o) if o >= 0 else Iv(self.b * o, self.a * o)
        if isinstance(o, Fr):
            n, d = o.numerator, o.denominator
            p, q = self.a * n, self.b * n
            if p > q:
                p, q = q, p
            return Iv(p // d, -((-q) // d))
        o = Iv.of(o)
        a, b, c, d = self.a, self.b, o.a, o.b
        if a >= 0 and c >= 0:
            lo, hi = a * c, b * d
        else:
            ps = (a * c, a * d, b * c, b * d)
            lo, hi = min(ps), max(ps)
        return Iv(lo >> P, -((-hi) >> P))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, int) and not isinstance(o, bool):
            if o == 0:
                raise ZeroDivisionError
            return self * Fr(1, o)
        if isinstance(o, Fr):
            return self * (1 / o)
        o = Iv.of(o)
        c, d = o.a, o.b
        if c <= 0 <= d:
            raise ZeroDivisionError("the divisor interval contains 0")
        a, b = self.a << P, self.b << P
        los = (a // c, a // d, b // c, b // d)
        his = (-((-a) // c), -((-a) // d), -((-b) // c), -((-b) // d))
        return Iv(min(los), max(his))

    def __rtruediv__(self, o):
        return Iv.of(o) / self


def sq(x):
    a, b = x.a, x.b
    if a >= 0:
        lo, hi = a * a, b * b
    elif b <= 0:
        lo, hi = b * b, a * a
    else:
        lo, hi = 0, max(a * a, b * b)
    return Iv(lo >> P, -((-hi) >> P))


def isq(x):
    """square root"""
    x = Iv.of(x)
    if x.a < 0:
        raise ValueError("square root of an interval that reaches below 0")
    lo = isqrt(x.a << P)
    t = x.b << P
    hi = isqrt(t)
    if hi * hi != t:
        hi += 1
    return Iv(lo, hi)


def _exp_point(n):
    """enclosure of exp(n 2^-P), n an integer"""
    if n < 0:
        return Iv(ONE, ONE) / _exp_point(-n)
    if n == 0:
        return Iv(ONE, ONE)
    m = max(0, n.bit_length() - P + 10)
    r = Iv(n >> m, -((-n) >> m))           # encloses n 2^-P 2^-m, and 0 <= r <= 2^-10
    term = Iv(ONE, ONE)
    s = Iv(ONE, ONE)
    J = 32
    for j in range(1, J):
        term = (term * r) / j
        s = s + term
    last = (term * r) / J                  # r^J / J!
    s = Iv(s.a, s.b + 2 * last.b)          # 0 <= sum_{j >= J} r^j/j! <= 2 r^J/J! for r <= 1/2
    for _ in range(m):
        s = sq(s)
    return s


def iexp(x):
    x = Iv.of(x)
    return Iv(_exp_point(x.a).a, _exp_point(x.b).b)


def _atanh_frac(z, J):
    """enclosure of atanh(z) = sum_{j>=0} z^(2j+1)/(2j+1) for a Fraction z with |z| <= 1/3"""
    if abs(z) > Fr(1, 3):
        raise ValueError
    zi = Iv.of(z)
    z2 = sq(zi)
    pw = zi
    s = zi
    for j in range(1, J):
        pw = pw * z2
        s = s + pw / (2 * j + 1)
    pw = pw * z2                           # z^(2J+1)
    # |tail| <= |z|^(2J+1) / ((2J+1)(1 - z^2)) <= (9/8) |z|^(2J+1) / (2J+1)
    bound = max(abs(pw.a), abs(pw.b)) * 9 // (8 * (2 * J + 1)) + 1
    return Iv(s.a - bound, s.b + bound)


LN2 = 2 * _atanh_frac(Fr(1, 3), 90)        # log 2 = 2 atanh(1/3)


def _log_point(n):
    """enclosure of log(n 2^-P), n a positive integer"""
    if n <= 0:
        raise ValueError("log of a non-positive number")
    k = n.bit_length() - P                 # n 2^-P lies in [2^(k-1), 2^k)
    m = Fr(n, 1 << (P + k)) if P + k >= 0 else Fr(n << (-(P + k)))
    if m < Fr(3, 4):                       # m in [1/2, 1) -> [3/4, 3/2)
        k -= 1
        m *= 2
    z = (m - 1) / (m + 1)                  # -1/7 <= z <= 1/5
    return LN2 * k + 2 * _atanh_frac(z, 60)


def ilog(x):
    x = Iv.of(x)
    return Iv(_log_point(x.a).a, _log_point(x.b).b)


def _sin_point(n):
    """enclosure of sin(n 2^-P) for 0 <= n 2^-P <= 2 (alternating series, decreasing terms)"""
    if not 0 <= n <= 2 * ONE:
        raise ValueError
    t = Iv(n, n)
    t2 = sq(t)
    term = t
    s = t
    for j in range(1, 40):
        term = (term * t2) / ((2 * j) * (2 * j + 1))
        s = s - term if j % 2 else s + term
    nxt = (term * t2) / (80 * 81)
    return Iv(s.a - nxt.b, s.b + nxt.b)


def _cos_point(n):
    if not 0 <= n <= 2 * ONE:
        raise ValueError
    t2 = sq(Iv(n, n))
    term = Iv(ONE, ONE)
    s = Iv(ONE, ONE)
    for j in range(1, 40):
        term = (term * t2) / ((2 * j - 1) * (2 * j))
        s = s - term if j % 2 else s + term
    nxt = (term * t2) / (79 * 80)
    return Iv(s.a - nxt.b, s.b + nxt.b)


def isin(x):
    """sin on an interval inside [0, 3/2], where sin increases"""
    x = Iv.of(x)
    if x.a < 0 or x.b > 3 * ONE // 2:
        raise ValueError("isin is for arguments in [0, 3/2]")
    return Iv(_sin_point(x.a).a, _sin_point(x.b).b)


def icos(x):
    """cos on an interval inside [0, 3/2], where cos decreases"""
    x = Iv.of(x)
    if x.a < 0 or x.b > 3 * ONE // 2:
        raise ValueError("icos is for arguments in [0, 3/2]")
    return Iv(_cos_point(x.b).a, _cos_point(x.a).b)


def _atan_inv(q, J):
    """enclosure of atan(1/q) (alternating series with decreasing terms)"""
    s = Fr(0)
    for j in range(J):
        s += Fr((-1) ** j, (2 * j + 1) * q ** (2 * j + 1))
    rem = Fr(1, (2 * J + 1) * q ** (2 * J + 1))
    return Iv(Iv.of(s - rem).a, Iv.of(s + rem).b)


PI = 16 * _atan_inv(5, 62) - 4 * _atan_inv(239, 20)      # Machin


def _euler():
    """Euler's constant from H_n = log n + gamma + 1/(2n) - sum_{k<=K} B_2k/(2k n^2k) + R,
    |R| <= |B_(2K+2)| / ((2K+2) n^(2K+2)) (the series is enveloping), with n = 128."""
    n, K = 128, 25
    B = [Fr(0)] * (2 * K + 3)
    B[0] = Fr(1)
    for m in range(1, 2 * K + 3):
        B[m] = -sum(comb(m + 1, j) * B[j] for j in range(m)) / (m + 1)
    H = sum(Fr(1, j) for j in range(1, n + 1))
    rat = H - Fr(1, 2 * n) + sum(B[2 * k] / (2 * k * n ** (2 * k)) for k in range(1, K + 1))
    rem = Iv.of(abs(B[2 * K + 2]) / ((2 * K + 2) * n ** (2 * K + 2)))
    r = Iv.of(rat) - LN2 * 7               # log 128 = 7 log 2
    return Iv(r.a - rem.b, r.b + rem.b)


GAM = _euler()
E = iexp(1)


# ---- printing and comparisons ---------------------------------------------------------
def _fmt(v, d):
    sgn = "-" if v < 0 else ""
    v = abs(v)
    if d == 0:
        return f"{sgn}{v}"
    return f"{sgn}{v // 10 ** d}.{v % 10 ** d:0{d}d}"


def dlo(x, d=10):
    """left endpoint, rounded down to d decimals"""
    return _fmt((x.a * 10 ** d) >> P, d)


def dhi(x, d=10):
    """right endpoint, rounded up to d decimals"""
    return _fmt(-((-x.b * 10 ** d) >> P), d)


def enc(x, d=10):
    return f"[{dlo(x, d)}, {dhi(x, d)}]"


def lo_fr(x):
    return Fr(x.a, ONE)


def hi_fr(x):
    return Fr(x.b, ONE)


def lt(x, y):
    """certified x < y"""
    return Iv.of(x).b < Iv.of(y).a


def le(x, y):
    """certified x <= y"""
    return Iv.of(x).b <= Iv.of(y).a


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    out(("PASS  " if ok else "FAIL  ") + name + (("   " + detail) if detail else ""))


def shown(name, x, text, kind, d=None):
    """Compare an enclosure with a decimal printed in the paper.
    kind 'ub': the paper uses the decimal as an upper bound, need x <= text;
         'lb': as a lower bound, need x >= text;
         'rnd': the decimal is x rounded to the nearest unit of its last digit;
         'trunc': the decimal is x cut after its last digit (printed with dots)."""
    t = Fr(text)
    nd = len(text.split(".")[1]) if "." in text else 0
    ulp = Fr(1, 10 ** nd)
    lo, hi = lo_fr(x), hi_fr(x)
    if kind == "ub":
        ok = hi <= t
    elif kind == "lb":
        ok = lo >= t
    elif kind == "rnd":
        ok = t - ulp / 2 <= lo and hi <= t + ulp / 2
    elif kind == "trunc":
        ok = (t <= lo and hi < t + ulp) if t >= 0 else (t - ulp < lo and hi <= t)
    else:
        raise ValueError(kind)
    check(f"{name}: paper prints {text} ({kind})", ok, enc(x, d if d is not None else max(nd + 4, 8)))
    return ok


# --------------------------------------------------------------------------------------
def self_test():
    out("== 0. Self-test of the arithmetic (not part of the certificate)")
    lits = {
        "pi": (PI, "3.14159265358979323846264338327950288419716939937510"),
        "log 2": (LN2, "0.69314718055994530941723212145817656807550013436025"),
        "Euler gamma": (GAM, "0.57721566490153286060651209008240243104215933593992"),
        "e": (E, "2.71828182845904523536028747135266249775724709369995"),
    }
    for nm, (x, lit) in lits.items():
        t = Fr(lit)
        eps = Fr(1, 10 ** 50)
        ok = t - eps <= lo_fr(x) and hi_fr(x) <= t + eps and (x.b - x.a) < (1 << 40)
        check(f"self-test {nm} agrees with its known 50 decimals, width below 2^-216", ok, enc(x, 30))
    import random
    rnd = random.Random(20261222)
    bad = 0
    worst = 0.0
    for _ in range(400):
        # dyadic test points, so that the float argument is exact
        q = Fr(rnd.randrange(1, 1 << 40), 1 << rnd.randrange(10, 60))
        xi = Iv.of(q)
        xf = float(q)
        tests = [("sqrt", isq(xi), math.sqrt(xf)), ("log", ilog(xi), math.log(xf))]
        if xf < 600:
            tests.append(("exp", iexp(xi), math.exp(xf)))
        if xf < 100:
            tests.append(("exp-", iexp(-xi), math.exp(-xf)))
        if xf <= 1.5:
            tests.append(("sin", isin(xi), math.sin(xf)))
            tests.append(("cos", icos(xi), math.cos(xf)))
        for nm, yi, yf in tests:
            lo, hi = float(lo_fr(yi)), float(hi_fr(yi))
            tol = 1e-14 * abs(yf) + 1e-15
            if not (lo - tol <= yf <= hi + tol):
                bad += 1
            if abs(yf) > 1e-20:
                worst = max(worst, abs((hi - lo) / yf))
    check("self-test: sqrt, log, exp, sin, cos enclosures contain the math-module values at 400 random points",
          bad == 0, f"misses {bad}, largest relative width seen in double precision {worst:.1e}")
    x = Iv.of(Fr(7, 3))
    y1 = iexp(ilog(x))
    y2 = ilog(iexp(x))
    check("self-test: exp(log x) and log(exp x) enclose x = 7/3",
          y1.a <= x.a and x.b <= y1.b and y2.a <= x.a and x.b <= y2.b and y1.b - y1.a < (1 << 30) and y2.b - y2.a < (1 << 30))
    s2 = isq(Iv.of(2))
    check("self-test: sqrt(2)^2 encloses 2", sq(s2).a <= 2 * ONE <= sq(s2).b)
    c, s = icos(Iv.of(Fr(11, 10))), isin(Iv.of(Fr(11, 10)))
    one = sq(c) + sq(s)
    check("self-test: sin^2 + cos^2 encloses 1 at 11/10", one.a <= ONE <= one.b and one.b - one.a < (1 << 20))


# --------------------------------------------------------------------------------------
def main():
    t_start = time.time()
    out("cert_iv.py: certified arithmetic for |F(N)| <= %d N log^3 N on RH (paper/main.tex)" % CT)
    out("Python %s; integers only, P = %d fractional bits, outward rounding" % (sys.version.split()[0], P))
    out("")
    self_test()
    out("")

    L2P = ilog(2 * PI)                      # log(2 pi)
    LOG14 = ilog(Iv.of(14))
    SQRT2 = isq(Iv.of(2))

    # ---------------------------------------------------------------------------------
    out("== 1. Inputs (exact decimals)")
    BPT = Fr("0.8603")                      # B <= 0.8603
    AQ = Fr("0.28")                         # |N(T) - N_m(T)| <= 0.28 log T
    RS = Fr("1.03883")                      # psi(x) < 1.03883 x
    PSI_C = Fr("1.04")                      # the rounded value used in the paper
    W = Fr("2.3")
    PHI = Fr("1.16556")
    H1 = 10
    N1 = 130000
    K2, K1, K0 = Fr("12.56364"), Fr("-23.15315"), Fr("32.66000")       # stated in Proposition B
    CR1S, CR2S = Fr("5.203"), Fr("0.0034")                              # stated in Proposition C
    out(f"B = {BPT}, zero-count constant {AQ}, psi constant {RS} (used as {PSI_C}), W = {W}, phi = {PHI}, h1 = {H1}, N1 = {N1}")
    out(f"stated (k2, k1, k0) = ({K2}, {K1}, {K0}) = ({float(K2)}, {float(K1)}, {float(K0)}); stated eps constants {CR1S}, {CR2S}")
    check("psi constant: 1.03883 <= 1.04", RS <= PSI_C)
    out("")

    # ---------------------------------------------------------------------------------
    out("== 2. Lemma 2.2 and Corollary A")
    c2 = L2P + ilog(Iv.of(Fr(3, 4))) / 2
    shown("c(2) = log 2pi + (1/2) log(3/4)", c2, "1.694", "lb")
    C1A = BPT / 3
    C1B = 2 * L2P * isq(Iv.of(BPT)) / (2 * SQRT2 - 1)
    C1C = sq(L2P)
    LOG6 = ilog(Iv.of(6))
    H4 = Fr(8, 3) + ((3 - LN2) * sq(3 - LN2) - (2 - LN2) * sq(2 - LN2)) / 3 \
        + ((4 - LOG6) * sq(4 - LOG6) - (3 - LOG6) * sq(3 - LOG6)) / 3
    shown("B/3", Iv.of(C1A), "0.28677", "ub")
    shown("C_B = 2 log(2pi) sqrt(B)/(2^(3/2) - 1)", C1B, "1.86464", "ub")
    shown("log^2(2pi)", C1C, "3.37780", "ub")
    shown("H(4)", H4, "9.01613", "trunc")
    out("")

    # ---------------------------------------------------------------------------------
    out("== 3. Proposition B: side conditions and the envelope (W = 2.3)")
    U = LN2 / 2
    WU = U * W
    check("W < 14.13 (only pairs of zeros of the same sign interact)", W < Fr("14.13"))
    check("W U <= pi (Lemma G needs W <= pi/U), and W U <= 3/2 for the sine routine", lt(WU, PI) and WU.b <= 3 * ONE // 2, enc(WU))
    sB = isin(WU) / WU
    pre = 4 * PI / (sq(sB) * (W * W))
    T14 = 14 / (2 * PI)
    NM14 = T14 * ilog(T14) - T14 + Fr(7, 8)
    out(f"N_m(14) = {enc(NM14, 12)}")
    shown("N_m(14)", NM14, "0.43199", "trunc")
    check("N_m(14) > 0", NM14.a > 0)
    alpha = 2 * (W * W) / PI + 4 * AQ * W
    beta = -(2 * (W * W) / PI) * L2P + 4 * AQ * (W * W) * Fr(2, 14) + 2 * NM14 * W + 4 * W ** 3 / (14 * PI)
    out(f"alpha = {enc(alpha)}   beta = {enc(beta)}   s = {enc(sB)}   4 pi/(W^2 s^2) = {enc(pre)}")
    shown("alpha", alpha, "5.9437", "trunc")
    shown("beta", beta, "-2.2493", "trunc")
    shown("s = sin(WU)/(WU)", sB, "0.8974", "trunc")
    check("4*0.28 = 1.12 and 0.28*4*2/14 = 0.16 (the printed coefficients of alpha and beta)",
          4 * AQ == Fr("1.12") and 4 * AQ * Fr(2, 14) == Fr("0.16"))
    check("beta < 0", beta.b < 0)
    check("beta - alpha log(2pi) < 0", (beta - alpha * L2P).b < 0)
    check("alpha log 14 + beta > 0 (Phi >= 0 on [14, inf))", (alpha * LOG14 + beta).a > 0, enc(alpha * LOG14 + beta))
    check("log 14 > 1/2 - beta/alpha (Phi decreases beyond t_*)", lt(Fr(1, 2) - beta / alpha, LOG14),
          enc(Fr(1, 2) - beta / alpha, 6) + " < " + enc(LOG14, 6))
    # antiderivative of (alpha log t + beta)(log t - log 2pi) at t = 14; it is dropped, so it must be >= 0
    A14 = 14 * (alpha * (sq(LOG14) - 2 * LOG14 + 2) + (beta - alpha * L2P) * (LOG14 - 1) - beta * L2P)
    check("the dropped lower-limit term of Step 3 is >= 0", A14.a > 0, "14 [..] = " + enc(A14, 6))
    e0 = 2 * ilog(Iv.of(Fr(29, 28)))        # 2 log(1 + 1/28) >= l - lambda
    m2 = 2 * alpha / PI
    m1 = (4 * alpha * e0 + 2 * (beta - alpha * L2P)) / PI
    m0 = (2 * alpha * sq(e0) + 4 * alpha - 2 * beta * L2P) / PI
    r2 = AQ * 2 * alpha
    r1 = AQ * (4 * alpha * e0 + 2 * beta + alpha / 2)
    r0 = NM14 * (alpha * LOG14 + beta) + AQ * (2 * alpha * sq(e0) + alpha * e0 / 2 + alpha / 4 + beta / 2)
    check("the c_1^2 bracket has nonnegative coefficients (so c_1^2 <= delta/7 may be used)", r2.a > 0 and r1.a > 0 and r0.a > 0,
          f"r2 {enc(r2, 6)} r1 {enc(r1, 6)} r0 {enc(r0, 6)}")
    kt2 = pre * (m2 + r2 / 7)
    kt1 = pre * (m1 + r1 / 7)
    kt0 = pre * (m0 + r0 / 7)
    out(f"exact envelope coefficients: k2* = {enc(kt2, 12)}  k1* = {enc(kt1, 12)}  k0* = {enc(kt0, 12)}")
    check("k2* <= stated k2", hi_fr(kt2) <= K2, f"{dhi(kt2, 9)} <= {K2}")
    check("k1* <= stated k1", hi_fr(kt1) <= K1, f"{dhi(kt1, 9)} <= {float(K1)}")
    check("k0* <= stated k0", hi_fr(kt0) <= K0, f"{dhi(kt0, 9)} <= {float(K0)}")
    shown("k2*", kt2, "12.563637", "trunc")
    shown("k1*", kt1, "-23.153154", "trunc")
    shown("k0*", kt0, "32.659998", "trunc")
    check("stated k's are within 1e-5 of the exact ones", K2 - lo_fr(kt2) < Fr(1, 10 ** 5) and K1 - lo_fr(kt1) < Fr(1, 10 ** 5)
          and K0 - lo_fr(kt0) < Fr(1, 10 ** 5))
    lead = 8 * alpha / (sq(sB) * (W * W))
    shown("8 alpha/(W^2 s^2), leading coefficient of the closed form", lead, "11.16", "rnd")
    shown("k2 (as printed in the remark after Prop. B)", Iv.of(K2), "12.56", "rnd")
    shown("k2/3", Iv.of(K2 / 3), "4.2", "rnd")
    out("")

    # ---------------------------------------------------------------------------------
    out("== 4. Proposition C")
    a = LN2
    b1 = K2 * (1 - 2 * a) + K1
    b0 = K2 * (3 * sq(a) - a + Fr(1, 2)) + K1 * (Fr(1, 2) - a) + K0
    shown("b1 = k2(1 - 2 log 2) + k1", b1, "-28.006", "rnd")
    shown("b0", b0, "52.814", "rnd")
    disc_f = (K2 + K1) ** 2 - 4 * K2 * (K2 / 2 + K1 / 2 + K0)          # exact rational
    check("f(L) = k2(L^2+L+1/2) + k1(L+1/2) + k0 has negative discriminant (f > 0)", disc_f < 0 and K2 > 0, f"disc = {float(disc_f):.3f}")
    disc_q = sq(b1) - 4 * K2 * b0
    check("F_q has negative discriminant (F_q > 0)", disc_q.b < 0, enc(disc_q, 4))
    vert = -(K2 + K1) / (2 * K2)
    check("f increases on [0.422, inf), and 0.422 < log 14", vert <= Fr("0.422") and lt(Fr("0.422"), LOG14), f"vertex of f = {float(vert):.6f}")
    CR1 = Fr(8, 3) * ((2 + SQRT2) / SQRT2) * (8 * isq(Iv.of(8))) * Fr(2, 56)
    CR2 = Fr(512) * Fr(8, 7) / Fr(56 ** 3)
    shown("(8/3)((2+sqrt2)/sqrt2) 8^(3/2) (2/56)", CR1, "5.2026", "trunc")
    check("eps constant: 5.2026.. <= 5.203", hi_fr(CR1) <= CR1S, dhi(CR1, 8))
    shown("512 (8/7) 56^-3", Iv.of(CR2), "0.00333", "trunc")
    check("eps constant: 512 (8/7)/56^3 <= 0.0034", CR2 <= CR2S, f"{float(CR2):.8f}")
    check("(2x/h)(5/16) x^2 (eta^2/2) = 20 h x with eta = 8h/x: 2 (5/16) 32 = 20", 2 * Fr(5, 16) * 32 == 20)
    check("second cross term: 2 * 8 * (4/9) * (64 + 8) = 512", 2 * 8 * Fr(4, 9) * 72 == 512)
    out("")

    # ---------------------------------------------------------------------------------
    out("== 5. Assembly: constants")
    check("phi = 1.16556 lies in (0, pi/2]", 0 < PHI and lt(Iv.of(PHI), PI / 2))
    phi_i = Iv.of(PHI)
    S0 = isin(phi_i) / phi_i
    LAM = 2 * phi_i / PI
    g_lo = isin(phi_i) - 2 * phi_i * icos(phi_i)
    phi_up = Iv.of(Fr("1.16557"))
    g_hi = isin(phi_up) - 2 * phi_up * icos(phi_up)
    check("the root of tan(phi) = 2 phi in (0, pi/2) lies in (1.16556, 1.16557)", g_lo.b < 0 and g_hi.a > 0,
          f"sin - 2 phi cos: {enc(g_lo, 8)} at 1.16556, {enc(g_hi, 8)} at 1.16557")
    shown("lambda_0 = 2 phi/pi", LAM, "0.742019", "rnd")
    shown("s = sin(phi)/phi", S0, "0.788470", "rnd")
    check("H' = lambda_0 h >= 1 for h >= h1", (LAM * H1).a >= ONE, enc(LAM * H1, 6))
    RHO = 4 * (E - 1) / (E + 1)
    out(f"rho_0 = 4(e-1)/(e+1) = {enc(RHO)}")
    MU1 = 1 - GAM
    MU2 = sq(1 - GAM) + sq(PI) / 6 - 1
    NU1 = -GAM
    NU2 = sq(GAM) + sq(PI) / 6
    E2C = K2
    E1C = 2 * MU1 * K2 + b1
    E0C = K2 * MU2 + b1 * MU1 + b0
    disc_s = sq(E1C) - 4 * K2 * E0C
    out(f"F_s(l) = k2 l^2 + e1 l + e0 with e1 = {enc(E1C, 8)}, e0 = {enc(E0C, 8)}")
    check("F_s has negative discriminant (F_s > 0, so Phi_1 increases)", disc_s.b < 0, enc(disc_s, 4))
    CH = ilog(8 * LAM * H1)                 # log(8 lambda_0 h1)
    LLO = -ilog(4 * LAM * RHO)              # -log(4 lambda_0 rho_0)

    def Eant(l):
        return l * (E0C + l * (E1C / 2 + l * (E2C / 3)))

    EANT_LLO = Eant(LLO)

    def Phi1(L):
        return Eant(L - CH) - EANT_LLO

    p3 = Iv.of(K2 / 3)
    p2 = -(CH * E2C) + E1C / 2
    p1 = E2C * sq(CH) - E1C * CH + E0C
    p0 = -(E2C / 3) * (CH * sq(CH)) + (E1C / 2) * sq(CH) - E0C * CH - EANT_LLO
    out(f"Phi_1(L) = p3 L^3 + p2 L^2 + p1 L + p0:  p3 = {enc(p3, 8)}  p2 = {enc(p2, 8)}  p1 = {enc(p1, 8)}  p0 = {enc(p0, 8)}")
    shown("p3 = k2/3", p3, "4.18788", "rnd")
    shown("p2", p2, "-59.9969", "rnd")
    shown("p1", p1, "331.821", "rnd")
    shown("p0", p0, "-506.507", "rnd")
    Lt = Iv.of(Fr(37, 3))
    polyv = ((p3 * Lt + p2) * Lt + p1) * Lt + p0
    d = Phi1(Lt) - polyv
    check("the two forms of Phi_1 agree at L = 37/3", d.a <= 0 <= d.b and d.b - d.a < (1 << 60))
    disc_p = sq(p1) - 4 * p2 * p0
    check("p2 L^2 + p1 L + p0 < 0 for all L (so Phi_1(L) <= (k2/3) L^3)", p2.b < 0 and disc_p.b < 0, "discriminant " + enc(disc_p, 2))
    Q2 = 2 * C1A * (57 ** 2 + 56 ** 2)
    Q15 = 2 * C1B * (57 * isq(Iv.of(57)) + 56 * isq(Iv.of(56)))
    Q1 = 2 * C1C * 113
    Q0 = 4 * H4
    G52 = 3 * isq(PI) / 4                   # Gamma(5/2)
    LAM2 = sq(LAM)
    LAM15 = LAM * isq(LAM)
    CLOG = ilog(RHO / (2 * H1))             # log(h_m/h1) = L + CLOG for N = e^L
    EXPLR = iexp(LAM * RHO / 2)
    INV_LS2 = 1 / (LAM2 * sq(S0))
    N1SQ = Fr(N1) ** 2

    def E_f(L):
        m = L - 3 * LN2                     # log(N/8)
        E1 = m + NU1
        E2 = sq(m) + 2 * m * NU1 + NU2
        return K2 * (E2 + E1 + Fr(1, 2)) + K1 * (E1 + Fr(1, 2)) + K0

    def kappas(L):
        N = iexp(L)
        hm = RHO * N / 2
        lg = L + CLOG
        k2_ = (Q2 * LAM2 * hm + 2 * Q15 * LAM15 * isq(hm) + Q1 * LAM * lg + Q0 / H1 + (CR1S * isq(E_f(L)) + CR2S) / H1) / N
        k3_ = (Fr(1, 2) + 1 / N) / (4 * H1)
        EHb = C1A * sq(N) / 2 + C1B * G52 * (N / 2) * isq(N / 2) + C1C * N / 2 + H4
        ER = sq(isq(EHb) + isq((N / 2 + 1) / 3))
        k4_ = LAM2 * sq(1 + EXPLR) * (RHO / 2) * ER / sq(N)
        A5 = C1A * LAM2 * hm + 2 * C1B * LAM15 * isq(hm) + C1C * LAM * lg + H4 / H1
        B5 = (LAM / 3) * lg + Fr(1, 3 * H1)
        k5_ = sq(1 + LAM * RHO / (2 * SQRT2)) * sq(isq(A5 / N) + isq(B5 / N))
        return k2_, k3_, k4_, k5_

    def Ksum(L):
        ks = kappas(L)
        return isq(ks[0]) + isq(ks[1]) + isq(ks[2]) + isq(ks[3])

    def cprime(L):
        return (E + 1) * iexp(1 / iexp(L)) / 4

    PCONST = Fr(1, 4) + Fr(26, 100) * (1 - LN2 - GAM) + Fr(26, 100) / N1SQ

    def PNL(L):
        """upper bound for P(N)/N when N = e^L >= N1"""
        return Fr(26, 100) * L + PCONST

    L1 = ilog(Iv.of(N1))
    out(f"L1 = log(130000) = {enc(L1, 12)}")
    ks1 = kappas(L1)
    out("kappa_2..kappa_5 at N1: " + "  ".join(enc(k, 6) for k in ks1))
    shown("kappa_2(N1)", ks1[0], "1874.35", "rnd")
    shown("kappa_3(N1)", ks1[1], "0.0125", "rnd")
    shown("kappa_4(N1)", ks1[2], "0.665", "rnd")
    shown("kappa_5(N1)", ks1[3], "0.344", "rnd")
    KN1 = Ksum(L1)
    shown("K(N1)", KN1, "44.81", "ub")
    shown("q2 lambda_0^2 rho_0/2", Q2 * LAM2 * RHO / 2, "1863.5", "rnd")
    # monotonicity side conditions
    check("rho_0 N1/(2 h1) >= e (log(h_m/h1)/N decreases for N >= N1)", le(E, RHO * N1 / (2 * H1)))
    qa = Iv.of(2 * K2)
    qb = 2 * K1 - 4 * GAM * K2
    qc = 2 * K2 * NU2 - 2 * GAM * K1 + 2 * K0
    dq = sq(qb) - 4 * qa * qc
    out(f"2 E_f - E_f' = A m^2 + B m + C with A = {enc(qa, 6)}, B = {enc(qb, 6)}, C = {enc(qc, 6)}, discriminant {enc(dq, 3)}")
    shown("A = 2 k2", qa, "25.1273", "rnd")
    shown("B", qb, "-75.3140", "rnd")
    shown("C", qc, "141.7533", "rnd")
    shown("discriminant of 2E_f - E_f'", dq, "-8575", "rnd")
    check("2 E_f - E_f' > 0 for all m (so E_f^(1/2)/N decreases)", dq.b < 0 and K2 > 0)
    # cross-check of the quadratic against E_f itself at one point
    mt = Iv.of(Fr(17, 2))
    Lt2 = mt + 3 * LN2
    dEf = K2 * (2 * mt + 2 * NU1 + 1) + K1
    dd = 2 * E_f(Lt2) - dEf - ((qa * mt + qb) * mt + qc)
    check("the quadratic equals 2 E_f - E_f' at m = 17/2", dd.a <= 0 <= dd.b and dd.b - dd.a < (1 << 60))
    check("P(N)/N bound increases in L and its constant term is positive (so P/(N L^3) decreases)", PCONST.a > 0, enc(PCONST, 8))
    check("Phi_1(L1) > 0 (the square root in the majorant is defined from L1 on)", Phi1(L1).a > 0, enc(Phi1(L1), 4))
    out("")

    # ---------------------------------------------------------------------------------
    out("== 6. Case (i): 2 <= N <= N1, no hypothesis")
    check("(1 + 1.03883)^2 <= 4.1616 = 2.04^2", (1 + RS) ** 2 <= Fr("4.1616") and Fr("2.04") ** 2 == Fr("4.1616"))
    v2 = Fr("4.1616") * 2 / (LN2 * sq(LN2))
    vN = Fr("4.1616") * N1 / (L1 * sq(L1))
    shown("4.1616 * 2/log^3 2", v2, "25.0", "ub")
    shown("4.1616 * N1/log^3 N1", vN, "331.4", "ub")
    check("e^3 lies in [2, N1] (N/log^3 N decreases up to e^3 and increases after)", lt(2, iexp(3)) and lt(iexp(3), N1))
    check(f"case (i): max(4.1616*2/log^3 2, 4.1616*N1/log^3 N1) < {CT}", lt(v2, CT) and lt(vN, CT), f"{dhi(v2, 4)}, {dhi(vN, 4)}")
    out("")

    # ---------------------------------------------------------------------------------
    out("== 7. Case (ii): cells on [L1, 2000]")
    L300 = Iv.of(300)
    K300 = Ksum(L300)
    C300 = cprime(L300)
    out(f"K(e^300) = {enc(K300, 10)}   c'(e^300) = {enc(C300, 12)}")
    TWENTY_LAM = 20 * LAM

    def cell(La, Lb):
        if La.a > L300.b:                   # certified L_a > 300: K and c' at e^300
            Kc, cc = K300, C300
        else:
            Kc, cc = Ksum(La), cprime(La)
        main = sq(isq(TWENTY_LAM * Phi1(Lb)) + Kc) * INV_LS2
        return 2 * cc * (main + 2 * H1 * PNL(Lb)) / (La * sq(La))

    STEP = Fr(1, 50)
    NCELLS = 99412
    check("99412 cells of width 0.02 cover [L1, 2000]: L1 + 99411/50 < 2000 <= L1 + 99412/50",
          (L1 + STEP * (NCELLS - 1)).b < 2000 * ONE and (L1 + STEP * NCELLS).a >= 2000 * ONE)
    def float_majorant(L):
        """the same majorant at a point, in double precision with the math module (cross-check only)"""
        g = 0.5772156649015329
        pi = math.pi
        a2 = math.log(2)
        k2, k1, k0 = float(K2), float(K1), float(K0)
        l2p = math.log(2 * pi)
        B = float(BPT)
        c1a = B / 3
        c1b = 2 * l2p * math.sqrt(B) / (2 ** 1.5 - 1)
        c1c = l2p ** 2
        h4 = 8 / 3 + ((3 - a2) ** 3 - (2 - a2) ** 3) / 3 + ((4 - math.log(6)) ** 3 - (3 - math.log(6)) ** 3) / 3
        phi = float(PHI)
        lam = 2 * phi / pi
        s0 = math.sin(phi) / phi
        rho = 4 * (math.e - 1) / (math.e + 1)
        b1f = k2 * (1 - 2 * a2) + k1
        b0f = k2 * (3 * a2 * a2 - a2 + 0.5) + k1 * (0.5 - a2) + k0
        mu1 = 1 - g
        mu2 = (1 - g) ** 2 + pi * pi / 6 - 1
        e1 = 2 * mu1 * k2 + b1f
        e0f = k2 * mu2 + b1f * mu1 + b0f
        ch = math.log(8 * lam * H1)
        llo = -math.log(4 * lam * rho)

        def ea(l):
            return k2 * l ** 3 / 3 + e1 * l * l / 2 + e0f * l

        phi1 = ea(L - ch) - ea(llo)
        Lk = min(L, 300.0)
        N = math.exp(Lk)
        hm = rho * N / 2
        m = Lk - math.log(8)
        E1 = m - g
        E2 = m * m - 2 * m * g + g * g + pi * pi / 6
        ef = k2 * (E2 + E1 + 0.5) + k1 * (E1 + 0.5) + k0
        q2 = 2 * c1a * (57 ** 2 + 56 ** 2)
        q15 = 2 * c1b * (57 ** 1.5 + 56 ** 1.5)
        q1 = 226 * c1c
        q0 = 4 * h4
        kk2 = (q2 * lam ** 2 * hm + 2 * q15 * lam ** 1.5 * math.sqrt(hm) + q1 * lam * math.log(hm / H1) + q0 / H1
               + (float(CR1S) * math.sqrt(ef) + float(CR2S)) / H1) / N
        kk3 = (0.5 + 1 / N) / (4 * H1)
        ehb = c1a * N * N / 2 + c1b * math.gamma(2.5) * (N / 2) ** 1.5 + c1c * N / 2 + h4
        er = (math.sqrt(ehb) + math.sqrt((N / 2 + 1) / 3)) ** 2
        kk4 = lam ** 2 * (1 + math.exp(lam * rho / 2)) ** 2 * (rho / 2) * er / N ** 2
        a5 = c1a * lam ** 2 * hm + 2 * c1b * lam ** 1.5 * math.sqrt(hm) + c1c * lam * math.log(hm / H1) + h4 / H1
        b5 = (lam / 3) * math.log(hm / H1) + 1 / (3 * H1)
        kk5 = (1 + lam * rho / (2 * math.sqrt(2))) ** 2 * (math.sqrt(a5 / N) + math.sqrt(b5 / N)) ** 2
        Kf = sum(math.sqrt(v) for v in (kk2, kk3, kk4, kk5))
        cp = (math.e + 1) * math.exp(1 / N) / 4
        pnl = 0.25 + 0.26 * (L - a2 + 1 - g) + 0.26 / N1 ** 2
        return 2 * cp * ((math.sqrt(20 * lam * phi1) + Kf) ** 2 / (lam * s0) ** 2 + 2 * H1 * pnl) / L ** 3

    agree = True
    for Ls in ("12", "20", "50", "100", "300", "1000", "1999.98"):
        Lq = Iv.of(Fr(Ls))
        v = cell(Lq, Lq)
        fv = float_majorant(float(Fr(Ls)))
        agree = agree and (float(lo_fr(v)) - 1e-9 * fv <= fv <= float(hi_fr(v)) + 1e-9 * fv)
        out(f"   majorant at the point L = {Ls}: {enc(v, 6)}   double precision: {fv:.6f}")
    check("self-test: the double-precision majorant agrees with the enclosures at these points to 1e-9", agree)
    worst_hi, worst_lo, worst_i = None, None, None
    done = 0
    if QUICK:
        out("--quick: the cells were NOT run")
        check("cells (skipped under --quick)", False)
    else:
        t0 = time.time()
        for i in range(NCELLS):
            La = L1 + STEP * i
            Lb = (L1 + STEP * (i + 1)) if i < NCELLS - 1 else Iv.of(2000)
            v = cell(La, Lb)
            if worst_hi is None or v.b > worst_hi:
                worst_hi, worst_i = v.b, i
            if worst_lo is None or v.a > worst_lo:
                worst_lo = v.a
            done += 1
            if done % 20000 == 0:
                out(f"   {done} cells done, running maximum {_fmt(-((-worst_hi * 10 ** 6) >> P), 6)}  ({time.time() - t0:.0f} s)")
        wmax = Iv(worst_lo, worst_hi)
        La_w = L1 + STEP * worst_i
        out(f"cells done: {done}; the largest cell value lies in {enc(wmax, 8)}; attained in cell {worst_i}, L_a = {enc(La_w, 4)}")
        check(f"every cell value is below {CT}", worst_hi < CT * ONE, f"max <= {dhi(wmax, 6)}")
        shown("largest cell value", wmax, "335.21", "ub")
    out("")

    # ---------------------------------------------------------------------------------
    out("== 8. Case (ii): tail L >= 2000")
    At = isq(TWENTY_LAM * (K2 / 3))
    L2000 = Iv.of(2000)
    tail = 2 * C300 * (sq(At + K300 / (2000 * isq(L2000))) * INV_LS2 + 2 * H1 * PNL(L2000) / (2000 ** 3))
    out(f"A = sqrt(20 lambda_0 k2/3) = {enc(At, 10)};  tail majorant at L = 2000: {enc(tail, 10)}")
    check(f"tail majorant at L = 2000 is below {CT}", tail.b < CT * ONE, f"<= {dhi(tail, 8)}")
    shown("tail majorant at L = 2000", tail, "337.603", "ub")
    Cinf = 40 * ((E + 1) / 4) * K2 / (3 * LAM * sq(S0))
    out(f"C_inf = 40 c'_inf k2/(3 lambda_0 s^2) = {enc(Cinf, 10)}")
    shown("C_inf", Cinf, "337.56", "rnd")
    check("C_inf <= tail majorant (consistency)", le(Cinf, tail))
    out("")

    # ---------------------------------------------------------------------------------
    out("== 9. Other numbers printed in the paper (not needed for the theorem)")
    # ratios of Proposition A at small X
    pp = {}
    for p in range(2, 201):
        if all(p % q for q in range(2, int(p ** 0.5) + 1)):
            pk = p
            while pk <= 200:
                pp[pk] = p
                pk *= p
    logs = {p: ilog(Iv.of(p)) for p in set(pp.values())}
    for X, txt in ((2, "0.32"), (3, "0.26"), (5, "0.21"), (10, "0.18"), (30, "0.12"), (100, "0.07")):
        psi = Iv.of(0)
        for n in range(2, X + 1):
            if n in pp:
                psi = psi + logs[pp[n]]
        tot = Iv.of(0)
        u = X
        for v in range(X + 1, 2 * X + 1):
            du, dv = u - psi, v - psi       # psi is constant on [u, v)
            tot = tot + (dv * sq(dv) - du * sq(du)) / 3
            if v in pp:
                psi = psi + logs[pp[v]]
            u = v
        bound = sq(isq(Iv.of(BPT)) * X + L2P * isq(Iv.of(X)))
        shown(f"Prop. A, X = {X}: int_X^2X (psi - x)^2 / bound", tot / bound, txt, "rnd")
    shown("1/(lambda_0 s^2)", 1 / (LAM * sq(S0)), "2.17", "rnd")
    shown("c'_inf = (e+1)/4", (E + 1) / 4, "0.93", "rnd")
    shown("ratio 13.149 (10^6)^2 / 338.01 in units of 10^10", Iv.of(Fr("13.149") * 10 ** 12 / Fr("338.01") / 10 ** 10), "3.9", "rnd")
    out("")

    # ---------------------------------------------------------------------------------
    out("== 10. Corollary on S(N) (N >= 100)")
    shown("2 log 2pi - 1/2", 2 * L2P - Fr(1, 2), "3.18", "ub")
    # 2 zeta'/zeta(-1) = 2(log 2pi - 1 + gamma) + 12 S/pi^2, S = sum_{n>=2} log n / n^2 = -zeta'(2)
    M = 3000
    S = Iv.of(0)
    for n in range(2, M + 1):
        S = S + ilog(Iv.of(n)) / (n * n)
    # log x / x^2 decreases for x >= 2:  (log(M+1) + 1)/(M+1) <= sum_{n > M} <= (log M + 1)/M
    t_lo = (ilog(Iv.of(M + 1)) + 1) / (M + 1)
    t_hi = (ilog(Iv.of(M)) + 1) / M
    S = Iv(S.a + t_lo.a, S.b + t_hi.b)
    z = 2 * (L2P - 1 + GAM) + 12 * S / sq(PI)
    out(f"-zeta'(2) in {enc(S, 8)};  2 zeta'/zeta(-1) in {enc(z, 8)}")
    shown("2 zeta'/zeta(-1)", z, "3.9701", "trunc")
    check("2 zeta'/zeta(-1) <= 3.98 and 2 log 2 <= 3.98", hi_fr(z) <= Fr("3.98") and hi_fr(2 * LN2) <= Fr("3.98"))
    # tail of the zeros: need, for N >= 100 and T = (N^2 - 1/4)^(1/2),
    #   4 N^(3/2) [ (log(T/2pi) + 1)/(2 pi T) + (0.56 log T + 0.14)/T^2 ] <= (2/pi) N^(1/2) log N.
    # With T <= N and N/T <= 1 + 1/(4N^2) it is enough that
    #   h(N) = log N/(4N^2) + 2 pi (1 + 1/(4N^2))^2 (0.56 log N + 0.14)/N <= log 2pi - 1,
    # and h decreases for N >= 100.
    LN100 = ilog(Iv.of(100))
    hN = LN100 / 40000 + 2 * PI * (Fr(40001, 40000) ** 2) * (Fr("0.56") * LN100 + Fr("0.14")) / 100
    check("corollary tail: h(100) <= log 2pi - 1", le(hN, L2P - 1), f"{enc(hN, 6)} <= {enc(L2P - 1, 6)}")
    check("2*0.28 = 0.56 and 0.28/2 = 0.14 (constants of the zero sum)", 2 * AQ == Fr("0.56") and AQ / 2 == Fr("0.14"))
    out("")

    # ---------------------------------------------------------------------------------
    nfail = sum(1 for _, ok in RESULTS if not ok)
    out("== Summary")
    out(f"checks: {len(RESULTS)}, failed: {nfail}")
    for nm, ok in RESULTS:
        if not ok:
            out("   FAILED: " + nm)
    if nfail == 0 and not QUICK:
        out(f"CERTIFIED: on RH, |F(N)| <= {CT} N log^3 N for every integer N >= 2, given the inputs listed in section 1")
        out("and the formulas of the paper. Largest cell value <= %s, tail <= %s, C_inf <= %s."
            % (dhi(wmax, 4), dhi(tail, 4), dhi(Cinf, 4)))
    else:
        out("NOT CERTIFIED in this run.")
    out(f"elapsed {time.time() - t_start:.0f} s")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "cert_iv.log" if not QUICK else "cert_iv_quick.log"), "w", newline="\n", encoding="ascii") as fh:
        fh.write("\n".join(LOG_LINES) + "\n")
    return 0 if (nfail == 0 and not QUICK) else 1


if __name__ == "__main__":
    sys.exit(main())
