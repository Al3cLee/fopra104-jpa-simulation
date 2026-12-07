"""Time-domain models: lab-frame parametric Duffing oscillator and rotating-frame Kerr envelope.

Both are integrated with a vectorised fixed-step RK4 (a standard explicit integrator); every
row of the state array is an independent parameter set, so whole sweeps run in one call.
The flux noise used in the notebooks is slow and smooth (quasi-static or Ornstein-Uhlenbeck
with correlation time >> 1/kappa), for which RK4 is appropriate.  White noise would need an
SDE scheme (Euler-Maruyama / stochastic Heun) instead.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import hbar

from . import model as M


def rk4(rhs, y0, t0, dt, n_steps, record=None):
    """Vectorised RK4.  `record(i, t, y)` is called after every step (for on-the-fly demodulation)."""
    y, t = np.array(y0, copy=True), t0
    for i in range(n_steps):
        k1 = rhs(t, y)
        k2 = rhs(t + dt / 2, y + dt / 2 * k1)
        k3 = rhs(t + dt / 2, y + dt / 2 * k2)
        k4 = rhs(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + dt
        if record is not None:
            record(i, t, y)
    return y


def lsq_amplitudes(t, sig, freqs):
    """Least-squares fit sig(t) (rows x time) to sum_k [a_k cos(w_k t) + b_k sin(w_k t)].

    Returns complex amplitudes c_k = a_k + i b_k, shape (rows, len(freqs)), so that the
    component at w_k is Re[c_k^* e^{i w_k t}] with |c_k| its amplitude.
    """
    cols = []
    for w in freqs:
        cols += [np.cos(w * t), np.sin(w * t)]
    B = np.stack(cols, axis=1)                                   # (time, 2K)
    coef, *_ = np.linalg.lstsq(B, sig.T, rcond=None)             # (2K, rows)
    coef = coef.T
    return coef[:, 0::2] + 1j * coef[:, 1::2]


def lsq_complex(t, sig, freqs):
    """Least-squares fit complex sig(t) (rows x time) to sum_k c_k exp(-i w_k t)."""
    B = np.exp(-1j * np.outer(t, freqs))                         # (time, K)
    coef, *_ = np.linalg.lstsq(B, sig.T, rcond=None)
    return coef.T


# ===================================================================== lab frame
def lab_frame_gain(u_dc, dphi_p, dev: M.Device = M.DEVICE, *, detuning_in_kappa=0.2,
                   n_cav=1.0, steps_per_period=40, settle_in_kappa=60.0, windows=2,
                   window_in_beats=2.0, kerr=True, retune_pump=True):
    """Reflection gain of a weak tone from the *lab-frame* oscillator

        x'' + kappa x' + w0(Phi(t))^2 x + beta(Phi(t)) x^3 = 2 sqrt(kappa_ext) w0dc u_in(t)
        u_out = u_in - (sqrt(kappa_ext)/w0dc) x',        Phi(t) = u_dc + dphi_p cos(w_p t)

    in units where omega_r = 1 and hbar = 1 (x^2 ~ 2n/w0).  The full nonlinear w0(Phi) and
    beta(Phi) = 4 w0^2 K / 3 are used, nothing is Taylor-expanded, and no rotating-wave
    approximation is made.  The pump is set to twice the time-averaged resonance
    (retune_pump=True), i.e. w_p = 2 sqrt(<w0^2(Phi(t))>), mimicking the fine-tuning in the lab.

    Parameters are broadcast: u_dc and dphi_p may be arrays of equal length (one row each).
    Returns dict with gain (baseline-referenced, linear), idler conversion, a convergence
    measure (relative change between the last two demodulation windows) and the pump freq.
    """
    u_dc, dphi_p = np.broadcast_arrays(np.atleast_1d(np.asarray(u_dc, float)),
                                       np.atleast_1d(np.asarray(dphi_p, float)))
    fr = dev.f_r
    ke, kap = dev.kappa_ext / fr, dev.kappa / fr               # dimensionless angular rates
    w0dc = M.f0(u_dc, dev) / fr

    theta = np.linspace(0, 2 * np.pi, 257)[:-1]
    if retune_pump:
        w0sq_avg = np.mean((M.f0(u_dc[:, None] + dphi_p[:, None] * np.cos(theta), dev) / fr) ** 2, axis=1)
        wp = 2 * np.sqrt(w0sq_avg)
    else:
        wp = 2 * w0dc
    delta = detuning_in_kappa * kap
    ws, wi = wp / 2 + delta, wp / 2 - delta

    X_res = np.sqrt(2 * n_cav / w0dc)            # unpumped on-resonance amplitude for n_cav photons
    U = X_res * kap / (2 * np.sqrt(ke))           # corresponding drive amplitude

    def w0sq_beta(t):
        phi = u_dc + dphi_p * np.cos(wp * t)
        w0 = M.f0(phi, dev) / fr
        beta = 4 * w0**2 * (M.kerr(phi, dev) / fr) / 3 if kerr else 0.0
        return w0**2, beta

    def rhs(t, y):
        x, v = y
        w0sq, beta = w0sq_beta(t)
        drive = 2 * np.sqrt(ke) * w0dc * U * np.cos(ws * t)
        return np.array([v, -kap * v - w0sq * x - beta * x**3 + drive])

    dt = 2 * np.pi / (np.max(w0dc) * steps_per_period)
    n_settle = int(settle_in_kappa / kap / dt)
    n_win = int(window_in_beats * 2 * np.pi / (2 * delta) / dt)
    n_total = n_settle + windows * n_win

    rows = len(u_dc)
    t_rec = np.empty(windows * n_win)
    out_rec = np.empty((rows, windows * n_win))

    def record(i, t, y):
        j = i - n_settle
        if j >= 0:
            t_rec[j] = t
            out_rec[:, j] = U * np.cos(ws * t) - np.sqrt(ke) / w0dc * y[1]

    # rows above threshold grow until the softening quartic lets them escape; flag them as NaN
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rk4(rhs, np.zeros((2, rows)), 0.0, dt, n_total, record)
    diverged = ~np.all(np.isfinite(out_rec), axis=1)
    out_rec[diverged] = 0.0

    gains, idlers, halves = [], [], []
    for k in range(windows):
        sl = slice(k * n_win, (k + 1) * n_win)
        # each row has its own frequencies -> fit row by row; the w_p/2 component detects
        # self-oscillation (above threshold the resonator radiates at w_p/2 without any input there)
        cs, ci, ch = [], [], []
        for r in range(rows):
            c = lsq_amplitudes(t_rec[sl], out_rec[r:r + 1, sl], [ws[r], wi[r], wp[r] / 2])[0]
            cs.append(c[0]); ci.append(c[1]); ch.append(c[2])
        gains.append(np.abs(np.array(cs)) ** 2 / U**2)
        idlers.append(np.abs(np.array(ci)) ** 2 / U**2)
        halves.append(np.abs(np.array(ch)) ** 2 / U**2)
    G, Gi = gains[-1], idlers[-1]
    oscillating = diverged | (halves[-1] > 10.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        conv = np.abs(gains[-1] - gains[-2]) / gains[-1] if windows > 1 else np.zeros_like(G)
    G, Gi, conv = (np.where(diverged, np.nan, a) for a in (G, Gi, conv))
    return dict(u_dc=u_dc, dphi_p=dphi_p, gain=G, idler=Gi, convergence=conv, diverged=diverged,
                oscillating=oscillating, half_pump_power=halves[-1],
                f_pump=wp * fr, f_signal=ws * fr)


# ===================================================================== rotating frame + Kerr
def envelope_gain(u_dc, P_in_dBm, G_target_dB, dev: M.Device = M.DEVICE, *,
                  detuning_in_kappa=0.1, dt_in_kappa=0.02, settle=None, n_harm=2):
    """Signal gain vs input power from the rotating-frame Kerr-parametric oscillator

        a' = -(kappa/2) a - i (Delta + K|a|^2) a - i g a^* + sqrt(kappa_ext) b_in e^{-i dw t}
        b_out = b_in e^{-i dw t} - sqrt(kappa_ext) a

    (angular units inside, frame at w_p/2, pump tuned to the small-signal resonance: Delta = 0).
    g is chosen per u_dc so that the small-signal centre gain equals G_target_dB.
    u_dc: (n_u,), P_in_dBm: (n_p,)  ->  gain array (n_u, n_p) (linear, baseline-referenced).
    """
    u_dc = np.atleast_1d(np.asarray(u_dc, float))
    P = np.atleast_1d(np.asarray(P_in_dBm, float))
    U, PP = np.meshgrid(u_dc, P, indexing="ij")
    U, PP = U.ravel(), PP.ravel()

    ke, ki = 2 * np.pi * dev.kappa_ext, 2 * np.pi * dev.kappa_int
    kap = ke + ki
    r = M.r_for_center_gain(10 ** (G_target_dB / 10), dev.kappa_ext, dev.kappa_int)
    g = r * kap / 2
    K = 2 * np.pi * M.kerr(U, dev)
    w0 = 2 * np.pi * M.f0(U, dev)
    b_in = np.sqrt(10 ** (PP / 10) * 1e-3 / (hbar * w0))      # sqrt(photons / s)
    dw = detuning_in_kappa * kap

    def rhs(t, a):
        return (-(kap / 2) * a - 1j * K * np.abs(a) ** 2 * a - 1j * g * np.conj(a)
                + np.sqrt(ke) * b_in * np.exp(-1j * dw * t))

    dt = dt_in_kappa / kap
    G0 = 10 ** (G_target_dB / 10)
    settle = settle if settle is not None else 40 * np.sqrt(G0) / kap
    n_settle = int(settle / dt)
    n_win = int(2 * 2 * np.pi / dw / dt)
    t_rec = np.empty(n_win)
    out = np.empty((len(U), n_win), complex)

    def record(i, t, a):
        j = i - n_settle
        if j >= 0:
            t_rec[j] = t
            out[:, j] = b_in * np.exp(-1j * dw * t) - np.sqrt(ke) * a

    rk4(rhs, np.zeros(len(U), complex), 0.0, dt, n_settle + n_win, record)
    freqs = dw * np.arange(-2 * n_harm - 1, 2 * n_harm + 2, 2)   # odd harmonics incl. +-dw
    c = lsq_complex(t_rec, out, freqs)
    sig = c[:, list(freqs).index(dw)]
    gain = np.abs(sig) ** 2 / b_in**2
    return gain.reshape(len(u_dc), len(P)), dict(r=r, g_Hz=g / (2 * np.pi))
