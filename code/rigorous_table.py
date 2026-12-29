"""The values at sample N (Table 1 of the paper) with upper Riemann sums, so that each printed C(N) is an upper bound
for |F(N)|/(N log^3 N) under RH (floating point aside; the printed value is rounded up).

What is bounded and how:
  |F(N)| <= 2c' [ 2 int_1^{N'/2} W(N,h) dh + 2 W(N,1) ].
  W(N,h) = int_0^{1/(2h)} |S|^2 is nonincreasing in h. So on a grid 1 = h_0 < h_1 < ... < h_m = N'/2,
    int_{h_i}^{h_{i+1}} W(N,h) dh <= (h_{i+1} - h_i) W(N,h_i),
  and W(N,h_i) <= min_{j <= i} Wbound(N,h_j)   (running minimum; only with --runmin).
  Wbound(N,h) = (I1 + I2) / (2 lam^2 h^2 s^2), H = lam h,
    I1 <= (1 + H/(sqrt2 N))^2 RR(H),           RR(y) = (sqrt(Hb(y)) + sqrt((y+1)/3))^2 >= int_0^y R^2,
    sqrt(I2) <= sqrt(Ew[J_R(.,H)]) + (H/N)(1 + e^{H/N}) sqrt(Ew[int_0^. R^2]),
    Ew[f] = int_0^inf e^{-s} f(N s/2) ds.
  J_R(y,H) and int_0^y R^2 are nondecreasing in y. On a grid 0 = s_0 < s_1 < ... < s_n = smax,
    int_{s_i}^{s_{i+1}} e^{-s} f(Ns/2) ds <= (e^{-s_i} - e^{-s_{i+1}}) min_{k >= i+1} fbound(N s_k/2),
  and the tail s > smax uses fbound(y) <= c0 y^2 (int R^2) and 4 c0 (y+H)^2 (J_R), c0 from the
  monotone ratio RR(x)/x^2, with int_a^inf e^{-s}(s+b)^2 ds = e^{-a}((a+b)^2 + 2(a+b) + 2).

Bounds for J:
  always    J(y,H) <= 2 Hb(y+H) + 2 Hb(y);
  H >= 1, y >= 56 H: Prop C, dyadic pieces summed directly;
  mode 'basic': for H < 1, J <= 2 H log(y+1) psi(y+1) + 2 H^2 y, psi(t) <= 1.04 t;
  mode 'triv' (all H > 0), with A = psi(t+H) - psi(t), B = floor(t+H) - floor(t), both >= 0,
      A <= (floor H + 1) log(y+H), B <= floor H + 1, int_0^y A <= H psi(y+H), int_0^y B <= H (y+H):
      J(y,H)   <= (floor H + 1) H log(y+H) psi(y+H) + H^2 y            ((A - H)^2 <= A^2 + H^2),
      J_R(y,H) <= (floor H + 1) H (log(y+H) psi(y+H) + y + H)         ((A - B)^2 <= A^2 + B^2).
  J_R(y,H) <= (sqrt(J(y,H)) + sqrt((y+1)/4))^2 in every mode.
Optional (--parseval): W(N,h) <= W(N,1) = (1/2) sum_n Lambda_0(n)^2 e^{-2n/N} <= P(N).

Usage: rigorous_table.py [--mode basic|triv] [--runmin] [--parseval] [--hdec 230] [--sratio 1.005] e1 e2 ...
"""
import numpy as np, sys, os, math, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import constants as cs

WSEL = 2.3
K2, K1, K0 = (float(v) for v in cs.kcoef(WSEL))
BPT = 0.8603
L2P = math.log(2*math.pi)
H4 = 8/3 + ((3-math.log(2))**3 - (2-math.log(2))**3)/3 + ((4-math.log(6))**3 - (3-math.log(6))**3)/3
PHI = 1.16556                     # any 0 < PHI <= pi is valid; this one is near the root of tan = 2 phi
LAM = 2*PHI/math.pi
SINC = math.sin(PHI)/PHI
PSI_C = 1.04                      # psi(t) <= 1.04 t for t > 0 (Rosser-Schoenfeld 1962, Thm 12: 1.03883)
EULER = 0.5772156649015329
C1A = BPT/3; C1B = 2*L2P*math.sqrt(BPT)/(2**1.5 - 1); C1C = L2P**2


def Hb(x):
    """Cor A: H(x) <= (B/3)x^2 + ... for x >= 4, and H(x) <= H(4) for x <= 4."""
    x = np.asarray(x, float)
    big = C1A*x*x + C1B*x**1.5 + C1C*x + H4
    return np.where(x <= 4, H4, big)


def RR(y):
    y = np.asarray(y, float)
    return (np.sqrt(Hb(y)) + np.sqrt((y+1)/3))**2


def fbr(L):
    return K2*(L*L + L + 0.5) + K1*(L + 0.5) + K0


def piece(x, h):
    """Prop B integrated over delta in [0, 8h/x] on [x/4, x/2] and [x/2, x], times 2x/h (Prop C)."""
    eta = 8*h/x; L = np.log(2/eta); Phi = eta*eta/2*fbr(L)
    return (2*x/h)*((5/16)*x*x*Phi + (4/3)*np.sqrt(eta*Phi)*((x/4)**-0.5 + (x/2)**-0.5)
                    + (4/9)*eta*((x/4)**-3 + (x/2)**-3))


def J_propC(y, H, mode='basic'):
    """y: array with y >= 56 H, H >= 1. Pieces [x/2, x] for x = y, y/2, ... while x >= 56 H,
    remainder int_0^{x_end} <= 2Hb(x_end + H) + 2Hb(x_end)."""
    nlev = np.floor(np.log2(y/(56*H))).astype(int) + 1
    # guard against rounding in log2: enforce y/2^(nlev-1) >= 56H and y/2^nlev < 56H
    nlev = np.where(y/2.0**(nlev-1) >= 56*H, nlev, nlev-1)
    nlev = np.where(y/2.0**nlev >= 56*H, nlev+1, nlev)
    J = int(nlev.max())
    j = np.arange(J)[:, None]
    X = y[None, :]/2.0**j
    mask = j < nlev[None, :]
    Xs = np.where(mask, X, 56*H)
    tot = np.sum(np.where(mask, piece(Xs, H), 0.0), axis=0)
    xe = y/2.0**nlev
    rem = 2*Hb(xe + H) + 2*Hb(xe)
    if mode != 'basic':
        rem = np.minimum(rem, (math.floor(H) + 1)*H*logp(xe+H)*PSI_C*(xe+H) + H*H*xe)
    return tot + rem


def logp(t):
    return np.log(np.maximum(t, 1.0))


def JR_bound(y, H, mode):
    y = np.asarray(y, float)
    J = 2*Hb(y + H) + 2*Hb(y)
    if H >= 1:
        m = y >= 56*H
        if m.any():
            J[m] = np.minimum(J[m], J_propC(y[m], H, mode))
    fl = math.floor(H) + 1
    if mode == 'basic':
        if H < 1:
            J = np.minimum(J, 2*H*np.log(y+1)*PSI_C*(y+1) + 2*H*H*y)
    else:
        J = np.minimum(J, fl*H*logp(y+H)*PSI_C*(y+H) + H*H*y)
    JR = (np.sqrt(J) + np.sqrt((y+1)/4))**2
    if mode != 'basic':
        JR = np.minimum(JR, fl*H*(logp(y+H)*PSI_C*(y+H) + y + H))
    return JR


class Grid:
    """cells [0, smin], then geometric with ratio 1.05 up to s = 0.01, then geometric with `ratio` up to smax."""
    def __init__(self, smin, smax, ratio, smid=0.01, ratio0=1.05):
        n0 = int(math.ceil(math.log(smid/smin)/math.log(ratio0)))
        n = int(math.ceil(math.log(smax/smid)/math.log(ratio)))
        s = np.concatenate([[0.0], np.geomspace(smin, smid, n0+1)[:-1], np.geomspace(smid, smax, n+1)])
        self.s = s; self.smax = smax
        self.w = np.exp(-s[:-1])*(-np.expm1(-(s[1:] - s[:-1])))   # int_{s_i}^{s_{i+1}} e^{-s} ds
        self.right = s[1:]


def Ew_upper(vals, g, tailcoef, b):
    """vals = bound of the (nondecreasing) true f at the right endpoints; tail: f(Ns/2) <= tailcoef (s+b)^2."""
    v = np.minimum.accumulate(vals[::-1])[::-1]
    a = g.smax; ab = a + b
    tail = tailcoef*math.exp(-a)*(ab*ab + 2*ab + 2)
    return float(np.sum(g.w*v)) + tail


def c0_at(x0):
    """RR(x) <= c0 x^2 for x >= x0 >= 4 (RR(x)/x^2 is nonincreasing there)."""
    return float((math.sqrt(float(Hb(x0)))/x0 + math.sqrt((x0+1)/3)/x0)**2)


def Wbound(N, h, g, ER, mode):
    H = LAM*h
    I1 = (1 + H/(math.sqrt(2)*N))**2*float(RR(H))
    y = N*g.right/2
    c0 = c0_at(N*g.smax/2)
    EJ = Ew_upper(JR_bound(y, H, mode), g, 4*c0*(N/2)**2, 2*H/N)
    I2 = (math.sqrt(EJ) + (H/N)*(1 + math.exp(H/N))*math.sqrt(ER))**2
    return 0.5/(LAM*LAM*h*h*SINC*SINC)*(I1 + I2)


def parseval_W1(N):
    """W(N,1) = (1/2) sum Lambda_0(n)^2 e^{-2n/N} <= (1/2)[N/2 + 1.04((N/2)(log(N/2) + 1 - gamma) + 1/(2N))]."""
    return 0.5*(N/2 + PSI_C*((N/2)*(math.log(N/2) + 1 - EULER) + 1/(2*N)))


def Fbound(N, mode='triv', runmin=True, parseval=False, hdec=230, sratio=1.005, smin=1e-9, smax=None):
    # the tail beyond smax is bounded through the crude O(y^2) growth, so it is of size N^2 e^{-smax};
    # smax = 60 + log N keeps it below N e^{-60}, far under the main term (with smax = 60 it was not, at N = 1e30)
    if smax is None:
        smax = 60.0 + math.log(N)
    g = Grid(smin, smax, sratio)
    ER = Ew_upper(RR(N*g.right/2), g, c0_at(N*g.smax/2)*(N/2)**2, 0.0)
    c = (math.e - 1)*(1 + 1/N); cp = (math.e + 1)*math.exp(1/N)/4; Np = c*N/cp
    hmax = Np/2
    m = max(8, int(math.ceil(hdec*math.log10(hmax))))
    hs = np.geomspace(1.0, hmax, m+1); hs[0] = 1.0; hs[-1] = hmax
    Ws = np.array([Wbound(N, float(h), g, ER, mode) for h in hs[:-1]])
    if parseval:
        Ws = np.minimum(Ws, parseval_W1(N))
    if runmin:
        Ws = np.minimum.accumulate(Ws)
    integral = float(np.sum(np.diff(hs)*Ws))
    return 2*cp*(2*integral + 2*Ws[0]), dict(hpts=m, ycells=len(g.w))


def up2(x):
    """round up to 2 decimals, after a relative margin of 1e-9 for floating point."""
    return math.ceil(x*(1 + 1e-9)*100)/100


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('exps', nargs='*', type=float, default=[3, 4, 6])
    ap.add_argument('--mode', default='triv')
    ap.add_argument('--runmin', action='store_true')
    ap.add_argument('--parseval', action='store_true')
    ap.add_argument('--hdec', type=int, default=230)
    ap.add_argument('--sratio', type=float, default=1.005)
    a = ap.parse_args()
    print(f"K2={K2:.6f} K1={K1:.6f} K0={K0:.6f} lam={LAM:.6f} s={SINC:.6f} mode={a.mode} runmin={a.runmin} "
          f"parseval={a.parseval} hdec={a.hdec} sratio={a.sratio}", flush=True)
    for e in a.exps:
        N = 10.0**e; t = time.time()
        fb, info = Fbound(N, a.mode, a.runmin, a.parseval, a.hdec, a.sratio)
        ln = math.log(N)
        print(f"N=1e{e:g}: C(N) <= {up2(fb/(N*ln**3)):.2f}  (raw {fb/(N*ln**3):.6f}; bound/N^1.5={fb/N**1.5:.4e}; "
              f"h-pts {info['hpts']}, y-cells {info['ycells']}, {time.time()-t:.0f}s)", flush=True)
