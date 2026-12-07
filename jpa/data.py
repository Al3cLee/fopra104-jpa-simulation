"""Loading and fitting the measured VNA traces and the flux curve."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import model as M
from .paths import DATA_DIR, RESULTS_DIR

# file pairs: (coil current uA, pump power dBm) -> (pump-off file, pump-on file)
GAIN_PAIRS = {
    (125.0, 0.0): ("0.125-0-0.csv", "0.125-0-1.csv"),
    (130.0, -10.0): ("0.13-10-0.csv", "0.13-10.csv"),
}


def load_vna(name):
    """R&S VNA export -> (f [Hz], |S21| [dB], phase [rad]).  Header uses latin-1 degree signs."""
    d = np.genfromtxt(DATA_DIR / name, delimiter=",", skip_header=3, usecols=(0, 1, 2),
                      encoding="latin-1")
    return d[:, 0], d[:, 1], np.deg2rad(d[:, 2])


def load_flux_curve():
    return pd.read_csv(RESULTS_DIR / "flux_curve.csv")


def load_gain_summary():
    return pd.read_csv(RESULTS_DIR / "gain_summary.csv")


# ------------------------------------------------------------------ pump-off dip
F_REF = 5.65e9


def background(f, a0, a1, ph0, tau):
    """Smooth line background: linear in dB, linear phase (residual electrical delay)."""
    amp = 10 ** ((a0 + a1 * (f - F_REF) / 1e8) / 20)
    return amp * np.exp(1j * (ph0 + 2 * np.pi * tau * (f - F_REF)))


def reflection_unpumped(f, f0, ke, ki, sign=-1):
    """Single-port reflection 1 - 2 ke / (ke + ki - 2 i s (f - f0)), rates are linewidths (Hz)."""
    return 1 - 2 * ke / (ke + ki - 2j * sign * (f - f0))


@dataclass
class DipFit:
    f0: float
    kappa_ext: float
    kappa_int: float
    a0: float
    a1: float
    ph0: float
    tau: float
    stderr: dict
    window: tuple

    @property
    def kappa(self):
        return self.kappa_ext + self.kappa_int

    @property
    def Q_l(self):
        return self.f0 / self.kappa

    @property
    def Q_ext(self):
        return self.f0 / self.kappa_ext

    @property
    def Q_int(self):
        return self.f0 / self.kappa_int

    @property
    def eta(self):
        return (self.kappa_ext - self.kappa_int) / self.kappa

    def baseline_dB(self, f):
        return self.a0 + self.a1 * (np.asarray(f) - F_REF) / 1e8

    def model(self, f):
        return background(f, self.a0, self.a1, self.ph0, self.tau) * reflection_unpumped(
            f, self.f0, self.kappa_ext, self.kappa_int)


def fit_dip(name, f_guess, half_window=180e6):
    """Complex fit of a pump-off trace: background x single-port reflection."""
    f, dB, ph = load_vna(name)
    sel = (f > f_guess - half_window) & (f < f_guess + half_window)
    f, z = f[sel], 10 ** (dB[sel] / 20) * np.exp(1j * ph[sel])

    # parameters in O(1) units: f0 [GHz], kappas [MHz], a0 [dB], a1 [dB/100MHz], ph0 [rad], tau [ns]
    scale = np.array([1e9, 1e6, 1e6, 1.0, 1.0, 1.0, 1e-9])

    def resid(q):
        p = q * scale
        m = background(f, *p[3:]) * reflection_unpumped(f, *p[:3])
        d = (m - z) / np.abs(z).mean()
        return np.r_[d.real, d.imag]

    # multi-start: resonance guesses around f_guess (incl. the deepest point) x residual delays
    near = np.abs(f - f_guess) < 50e6
    f_starts = np.unique(np.r_[f_guess + np.arange(-30e6, 31e6, 5e6), f[near][np.argmin(np.abs(z[near]))]])
    a1_0 = np.polyfit((f - F_REF) / 1e8, 20 * np.log10(np.abs(z)), 1)[0]
    lo = np.array([(f_guess - 60e6) / 1e9, 0.1, 0.0, -120, -10, -50, -1000])
    hi = np.array([(f_guess + 60e6) / 1e9, 300, 300, 0, 10, 50, 1000])
    best = None
    for f_start in f_starts:
        for tau0 in (-5.0, 0.0, 5.0):
            q0 = [f_start / 1e9, 30.0, 5.0, np.median(dB[sel]), a1_0, np.angle(z[0]), tau0]
            r = least_squares(resid, q0, bounds=(lo, hi), xtol=1e-12, ftol=1e-12)
            if best is None or r.cost < best.cost:
                best = r
    J = best.jac / scale                      # Jacobian w.r.t. SI parameters
    best_x = best.x * scale
    dof = J.shape[0] - J.shape[1]
    s2 = 2 * best.cost / dof
    nrm = np.linalg.norm(J, axis=0)
    nrm[nrm == 0] = 1.0
    Js = J / nrm
    cov = np.linalg.pinv(Js.T @ Js) / np.outer(nrm, nrm) * s2
    names = ["f0", "kappa_ext", "kappa_int", "a0", "a1", "ph0", "tau"]
    se = dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None))))
    return DipFit(*best_x, stderr=se, window=(f.min(), f.max()))


# ------------------------------------------------------------------ pumped trace
@dataclass
class GainFit:
    f_half_pump: float
    g: float
    dip: DipFit
    cost: float

    @property
    def r(self):
        return self.g / (self.dip.kappa / 2)

    def gain_dB(self, f):
        gs, _ = M.reflection_pumped(f, self.dip.f0, self.dip.kappa_ext, self.dip.kappa_int,
                                    self.f_half_pump, self.g)
        return 10 * np.log10(np.abs(gs) ** 2)


def fit_pumped(name_on, dip: DipFit):
    """Fit |S21|_on (dB) with the linear pumped-resonator model on the pump-off background.

    Free parameters: half the pump frequency and the coupling g; f0, kappa_ext and kappa_int
    are held at the pump-off values.  With 13.3 MHz sampling only a few points lie on the gain
    peak, so the fit is illustrative (it gives a consistent r and pump detuning, not tight errors).
    """
    f, dB, _ = load_vna(name_on)
    lo, hi = dip.window
    sel = (f >= lo) & (f <= hi)
    f, dB = f[sel], dB[sel]
    base = dip.baseline_dB(f)
    k = dip.kappa

    def resid(q):                       # q = [f_p/2 (GHz), g (MHz)]
        gs, _ = M.reflection_pumped(f, dip.f0, dip.kappa_ext, dip.kappa_int, q[0] * 1e9, q[1] * 1e6)
        return 10 * np.log10(np.abs(gs) ** 2) + base - dB

    best = None
    for fp2 in np.arange(dip.f0 - 40e6, dip.f0 + 40e6, 2e6):
        for g in np.linspace(0.05, 0.49, 8) * k:
            r = least_squares(resid, [fp2 / 1e9, g / 1e6],
                              bounds=([(dip.f0 - 80e6) / 1e9, 0], [(dip.f0 + 80e6) / 1e9, 0.499 * k / 1e6]),
                              xtol=1e-12, ftol=1e-12)
            if best is None or r.cost < best.cost:
                best = r
    best.x = best.x * np.array([1e9, 1e6])
    return GainFit(best.x[0], best.x[1], dip, best.cost)
