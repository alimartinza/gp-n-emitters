#!/usr/bin/env python
"""
check_sensitivity.py -- sensitivity of delta_phi to the two chiral conditions
(Sec. "Numerical verification").

The paper quotes, for N = 2, n = 2 after six Rabi periods,
    |d delta_phi / d D_Delta|  ~  10 x |d delta_phi / d D_chi|,
with
    D_Delta = Delta - chi(2n - N)   varied through Delta   (chi, k, J fixed),
    D_chi   = chi - 2(k - J)        varied through J or k  (Delta, chi fixed).

Initial state: balanced state of the doublet, |u> = (|E+> + |E->)/sqrt(2).
delta_phi = phi_g - phi_u at t = 6 T_R (T_R = pi/Omega), from the closed ket
exp(-i h t)|u> and the normalized no-jump ket exp(-i(h - i Gamma)t)|u>, which is
exactly the GP-carrying eigenvector of rho(t) (Sec. "Non-Hermitian Hamiltonian
for the initial block").  Each phase is computed with the discrete Bargmann
invariant, which does not depend on the phases of the sampled kets.  The slopes
are central differences at the chiral condition.

On the chiral condition the traceless block does not depend on k and J, so the
slopes do not depend on the point of the condition used as reference.  This is
checked for J = +0.15 (the paper's value) and J = -0.15.

Run:  python check_sensitivity.py      (a few seconds)
"""
import numpy as np
from numpy.linalg import eigh, norm
from scipy.linalg import expm

N, n = 2, 2
GAM, P = 0.1, 0.05          # cavity and emitter decay rates (units of g)
NCYC, SPC = 6, 2000         # Rabi periods, time steps per Rabi period
EPS = 1e-3                  # finite-difference step


def block(D, chi, k, J, g=1.0):
    """Symmetric-sector block (S = N/2), traceless (frame rotating with the mean energy)."""
    d = min(N, n) + 1
    m = np.arange(d)
    eps = D * (m - N / 2) + chi * (n - m) ** 2 + 2 * k * m * (N - m) \
        + (J / 2) * ((2 * m - N) ** 2 - N)
    H = np.diag(eps).astype(float)
    for mm in range(d - 1):
        H[mm, mm + 1] = H[mm + 1, mm] = g * np.sqrt((mm + 1) * (N - mm) * (n - mm))
    return H - np.mean(eps) * np.eye(d)


m = np.arange(min(N, n) + 1)
GAMMA = 0.5 * np.diag(GAM * (n - m) + P * m)     # Gamma = (gamma/2) N_ph + (p/2) N_at
PAR = np.diag((-1.0) ** m)                       # parity operator P


def reference(k, J):
    """Parameters on the chiral condition, the state |u>, and the Rabi period."""
    chi = 2 * (k - J)
    D = chi * (2 * n - N)
    w, V = eigh(block(D, chi, k, J))
    ep = V[:, np.argmax(w)]                      # |E+>
    u = (ep + PAR @ ep) / norm(ep + PAR @ ep)    # (|E+> + |E->)/sqrt(2)
    return D, chi, u, np.pi / w.max()


def phase(M, psi0, T):
    """Geometric phase at time T of the normalized evolution with generator M."""
    U = expm(-1j * M * T / (NCYC * SPC))
    v = psi0.astype(complex)
    conn = 0.0
    for _ in range(NCYC * SPC):
        w = U @ v
        w /= norm(w)
        conn += np.angle(np.vdot(v, w))
        v = w
    return np.angle(np.vdot(psi0, v)) - conn


def dphi(D, chi, k, J, u, TR):
    h = block(D, chi, k, J)
    T = NCYC * TR
    d = phase(h - 1j * GAMMA, u, T) - phase(h, u, T)
    return (d + np.pi) % (2 * np.pi) - np.pi


print(f"N={N}, n={n}, gamma={GAM}, p={P}, t = {NCYC} T_R, initial state |u>")
for k, J in [(0.25, 0.15), (0.25, -0.15)]:
    D, chi, u, TR = reference(k, J)
    d0 = dphi(D, chi, k, J, u, TR)
    s_D = (dphi(D + EPS, chi, k, J, u, TR) - dphi(D - EPS, chi, k, J, u, TR)) / (2 * EPS)
    # D_chi = chi - 2(k - J): J -> J + e/2 raises it by e, and so does k -> k - e/2
    s_J = (dphi(D, chi, k, J + EPS / 2, u, TR) - dphi(D, chi, k, J - EPS / 2, u, TR)) / (2 * EPS)
    s_k = (dphi(D, chi, k - EPS / 2, J, u, TR) - dphi(D, chi, k + EPS / 2, J, u, TR)) / (2 * EPS)
    print(f"\n  reference point k={k}, J={J:+.2f} (chi={chi:.2f}, Delta={D:.2f}):")
    print(f"    delta_phi on the chiral condition        = {d0:+.1e}")
    print(f"    d delta_phi / d D_Delta                  = {s_D:+.4f}")
    print(f"    d delta_phi / d D_chi  (through J)       = {s_J:+.4f}")
    print(f"    d delta_phi / d D_chi  (through k)       = {s_k:+.4f}")
    print(f"    ratio |D_Delta slope| / |D_chi slope|    = {abs(s_D / s_J):.1f}   (paper: ~10)")
