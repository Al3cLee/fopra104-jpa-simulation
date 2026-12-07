"""Lumped/distributed model of the flux-driven JPA used in all notebooks.

Conventions
-----------
* Flux is measured in units of Phi_0:  u = Phi_ext / Phi_0,  x = pi * u.
* Frequencies and rates are *cyclic* (Hz).  kappa means kappa/2pi, K means K/2pi, etc.
  Angular quantities are only formed inside the time integrators.
* The resonance follows Eq. (1.19) of the manual,
      f0(u) = f_r / [1 + (L_s(u) + L_loop/4) / L_r],   L_s(u) = L_s0 / |cos phi(u)|,
  where phi + (pi beta_L/2) sin phi = pi u includes the (small) loop screening exactly as in the
  report's flux fit; Device(screening=False) gives phi = pi u, i.e. Eq. (1.11).
  Every closed-form derivative below is derived symbolically in notebook 01 (symbolica) and
  checked there against these numpy implementations.
* Kerr coefficient: lumped single-mode model of the lambda/4 resonator seen from the current
  antinode (mode inductance L_m = L_r/2, so that the linear tuning agrees with Eq. (1.19)),
  in series with the SQUID.  Eliminating the SQUID node to quartic order gives
      hbar*K = -(E_s/2) * (p*phi_zpf)^4,      p = L_s / (L_m + L_s + L_loop/4)
  i.e.  K = -(pi^2 hbar w0^2 / 2 Phi_0^2) * p^3 * L_tot   (angular units).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import h, hbar, e, k as k_B

PHI0 = h / (2 * e)


@dataclass(frozen=True)
class Device:
    # --- from the flux fit reported in results.tex / flux_fit_parameters.csv ---
    f_r: float = 5.9224882463151385e9          # bare resonance (Hz)
    I_c: float = 0.5511350011808357e-6         # critical current of ONE junction (A)
    period_uA: float = 331.33433465993807      # coil current per flux quantum (uA)
    offset_uA: float = -4.913967768794643      # coil current of the flux maximum nearest 0 (uA)
    # --- fixed in the fit (manual values) ---
    L_r: float = 20e-9                          # total inductance of the bare resonator (H)
    L_loop: float = 10e-12                      # SQUID loop inductance (H)
    # --- loss rates (Hz), from the pump-off reflection dip at 125 uA (notebook 03) ---
    kappa_ext: float = 32.1e6
    kappa_int: float = 4.0e6
    T: float = 4.2                              # bath temperature (K)
    screening: bool = True                      # self-consistent loop flux (as in the report's fit)

    @property
    def L_s0(self) -> float:
        """SQUID inductance at zero flux, Phi0 / (4 pi I_c)."""
        return PHI0 / (4 * np.pi * self.I_c)

    @property
    def L_m(self) -> float:
        """Lumped mode inductance of the lambda/4 line seen from the current antinode."""
        return self.L_r / 2

    @property
    def kappa(self) -> float:
        return self.kappa_ext + self.kappa_int

    def with_(self, **kw) -> "Device":
        return replace(self, **kw)


DEVICE = Device()


# ---------------------------------------------------------------- flux bookkeeping
def flux_from_current(I_uA, dev: Device = DEVICE):
    """Coil current (uA) -> external flux in units of Phi0 (unwrapped)."""
    return (np.asarray(I_uA, float) - dev.offset_uA) / dev.period_uA


def current_from_flux(u, dev: Device = DEVICE):
    return np.asarray(u, float) * dev.period_uA + dev.offset_uA


def wrap(u):
    """Wrap flux to [-1/2, 1/2)."""
    u = np.asarray(u, float)
    return u - np.floor(u + 0.5)


# ---------------------------------------------------------------- tuning curve
def screening_coefficient(dev: Device = DEVICE):
    """a = pi L_loop I_c / Phi0 = pi beta_L / 2 in  phi + a sin(phi) = pi u  (symmetric SQUID, I_tr = 0)."""
    return np.pi * dev.L_loop * dev.I_c / PHI0 if dev.screening else 0.0


def squid_phase(u, dev: Device = DEVICE):
    """Equilibrium phase phi_- on the branch through the flux maximum: phi + a sin phi = pi*wrap(u).

    This is Eq. (1.8) at zero transport current (phi_+ = 0).  beta_L = 0.005 is small, but near half
    flux, where cos(phi) is small, the correction to L_s is several percent.
    """
    a = screening_coefficient(dev)
    target = np.pi * wrap(u)
    if a == 0.0:
        return target
    phi = target - a * np.sin(target)                  # first-order start, error O(a^2)
    for _ in range(2):                                  # Newton: quadratic -> machine precision
        phi = phi - (phi + a * np.sin(phi) - target) / (1 + a * np.cos(phi))
    return phi


def L_s(u, dev: Device = DEVICE):
    return dev.L_s0 / np.abs(np.cos(squid_phase(u, dev)))


def L_eff(u, dev: Device = DEVICE):
    return L_s(u, dev) + dev.L_loop / 4


def f0(u, dev: Device = DEVICE):
    """Eq. (1.19)."""
    return dev.f_r / (1 + L_eff(u, dev) / dev.L_r)


def _dL(u, dev):
    """dL_s/du and d^2L_s/du^2 on the wrapped branch, including screening via phi(u).

    With phi' = pi / (1 + a cos phi) and phi'' = a sin(phi) phi'^3 / pi (implicit differentiation,
    derived in notebook 01):  L_s' = L_s0 (s/c^2) phi',  L_s'' = L_s0 [(c^2+2s^2)/c^3 phi'^2 + (s/c^2) phi''].
    """
    a = screening_coefficient(dev)
    phi = squid_phase(u, dev)
    c, s = np.cos(phi), np.sin(phi)      # c > 0 on the wrapped branch
    p1 = np.pi / (1 + a * c)
    p2 = a * s * p1**3 / np.pi
    d1 = dev.L_s0 * s / c**2 * p1
    d2 = dev.L_s0 * ((c**2 + 2 * s**2) / c**3 * p1**2 + s / c**2 * p2)
    return d1, d2


def df0_du(u, dev: Device = DEVICE):
    """Slope of the tuning curve, Hz per Phi0."""
    L = L_eff(u, dev)
    d1, _ = _dL(u, dev)
    return -dev.f_r * dev.L_r * d1 / (dev.L_r + L) ** 2


def d2f0_du2(u, dev: Device = DEVICE):
    """Curvature of the tuning curve, Hz per Phi0^2."""
    L = L_eff(u, dev)
    d1, d2 = _dL(u, dev)
    return -dev.f_r * dev.L_r * (d2 * (dev.L_r + L) - 2 * d1**2) / (dev.L_r + L) ** 3


# ---------------------------------------------------------------- nonlinearity
def participation(u, dev: Device = DEVICE):
    return L_s(u, dev) / (dev.L_m + L_eff(u, dev))


def kerr(u, dev: Device = DEVICE):
    """Kerr coefficient K/2pi in Hz (negative: frequency drops with photon number)."""
    w0 = 2 * np.pi * f0(u, dev)
    p = participation(u, dev)
    L_tot = dev.L_m + L_eff(u, dev)
    K_ang = -(np.pi**2 * hbar * w0**2 / (2 * PHI0**2)) * p**3 * L_tot
    return K_ang / (2 * np.pi)


def max_supercurrent(u, dev: Device = DEVICE):
    return 2 * dev.I_c * np.abs(np.cos(squid_phase(u, dev)))


# ---------------------------------------------------------------- pumping
def pump_coupling(u, dPhi_p, dev: Device = DEVICE):
    """Parametric coupling g/2pi (Hz) for a pump-flux amplitude dPhi_p (Phi0).

    The pump swings the resonance by df0/du * dPhi_p; g is half of that swing, so that the
    threshold g = kappa/2 means 'the pump moves the resonance by one linewidth'.
    g equals eps*omega0 in the manual's Eqs. (1.22)-(1.23).
    """
    return 0.5 * np.abs(df0_du(u, dev)) * dPhi_p


def threshold_pump_flux(u, dev: Device = DEVICE):
    """Pump-flux amplitude (Phi0) at which g = kappa/2."""
    return dev.kappa / np.abs(df0_du(u, dev))


def pump_induced_shift(u, dPhi_p, dev: Device = DEVICE):
    """Time-averaged shift of f0 caused by the pump (Hz), (1/4) f0'' dPhi_p^2."""
    return 0.25 * d2f0_du2(u, dev) * dPhi_p**2


# ---------------------------------------------------------------- linear gain (RWA, exact steady state)
def reflection_pumped(f, f0_, kappa_ext, kappa_int, f_half_pump, g):
    """Steady-state reflection of a weak tone at f from the pumped, linear resonator.

    Frame rotating at f_half_pump = f_p/2.  Solves the 2x2 signal-idler system exactly,
    for arbitrary pump detuning Delta = f0 - f_p/2.  For Delta = 0 this reproduces
    Eqs. (1.22)-(1.23) of the manual with eps*omega0 = g (checked symbolically in notebook 01).
    Returns (signal reflection coefficient, idler conversion amplitude).
    All arguments in Hz (cyclic); the 2pi factors cancel.
    """
    f = np.asarray(f, float)
    k = kappa_ext + kappa_int
    Delta = f0_ - f_half_pump
    dw = f - f_half_pump
    a11 = -1j * dw + 1j * Delta + k / 2
    a22 = -1j * dw - 1j * Delta + k / 2
    det = a11 * a22 - g**2
    A = np.sqrt(kappa_ext) * a22 / det          # signal amplitude in the resonator
    Bc = 1j * g * np.sqrt(kappa_ext) / det      # conjugate idler amplitude in the resonator
    gamma_s = 1 - np.sqrt(kappa_ext) * A
    gamma_i = -np.sqrt(kappa_ext) * Bc
    return gamma_s, gamma_i


def center_gain(r, kappa_ext, kappa_int):
    """Eq. (1.24 of the report) G_s(0) = ((eta + r^2)/(1 - r^2))^2, r = g/(kappa/2)."""
    eta = (kappa_ext - kappa_int) / (kappa_ext + kappa_int)
    return ((eta + r**2) / (1 - r**2)) ** 2


def r_for_center_gain(G, kappa_ext, kappa_int):
    """Invert center_gain for r in [0, 1)."""
    eta = (kappa_ext - kappa_int) / (kappa_ext + kappa_int)
    s = np.sqrt(G)
    return np.sqrt((s - eta) / (1 + s))


def instability_rate(g, Delta, kappa):
    """Largest real part of the linear-system eigenvalues (Hz, cyclic); > 0 means oscillation."""
    root = np.sqrt(np.asarray(g**2 - Delta**2, complex))
    return -kappa / 2 + root.real


# ---------------------------------------------------------------- noise
def n_thermal(f, T):
    return 1.0 / np.expm1(h * np.asarray(f, float) / (k_B * T))


def added_noise_bound(G, n_th=0.0):
    """Input-referred added noise of an ideal phase-preserving amplifier, (n_th + 1/2)(1 - 1/G)."""
    return (n_th + 0.5) * (1 - 1 / np.asarray(G, float))


# ---------------------------------------------------------------- flux noise (quasi-static)
def gain_with_flux_offset(u_dc, delta_u, G_target_dB, dev: Device = DEVICE, signal_offset_in_kappa=0.03):
    """Signal gain when the bias flux is displaced by delta_u from the calibrated point.

    Protocol (what is held fixed): at the noiseless bias u_dc the pump is tuned to the resonance
    including its pump-induced shift, and its flux amplitude is chosen so that the centre gain
    equals G_target_dB.  A slow flux offset delta_u then (i) detunes the resonance from f_p/2 and
    (ii) changes the slope, hence the coupling g.  Valid adiabatically (noise slower than 1/kappa).

    Returns (gain [linear, NaN where the device is above threshold], unstable mask, dPhi_p).
    """
    u_dc, delta_u = np.broadcast_arrays(np.asarray(u_dc, float), np.asarray(delta_u, float))
    r = r_for_center_gain(10 ** (G_target_dB / 10), dev.kappa_ext, dev.kappa_int)
    g0 = r * dev.kappa / 2
    dphi_p = 2 * g0 / np.abs(df0_du(u_dc, dev))
    f_half_pump = f0(u_dc, dev) + pump_induced_shift(u_dc, dphi_p, dev)
    u = u_dc + delta_u
    f0_n = f0(u, dev) + pump_induced_shift(u, dphi_p, dev)
    g = 0.5 * np.abs(df0_du(u, dev)) * dphi_p
    gs, _ = reflection_pumped(f_half_pump + signal_offset_in_kappa * dev.kappa, f0_n,
                              dev.kappa_ext, dev.kappa_int, f_half_pump, g)
    unstable = instability_rate(g, f0_n - f_half_pump, dev.kappa) > 0
    G = np.where(unstable, np.nan, np.abs(gs) ** 2)
    return G, unstable, dphi_p


def ornstein_uhlenbeck(n, dt, tau, sigma, rng):
    """Stationary OU process (exact discretisation): correlation time tau, rms sigma."""
    a = np.exp(-dt / tau)
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    noise = rng.normal(0, sigma * np.sqrt(1 - a**2), n)
    for i in range(1, n):
        out[i] = a * out[i - 1] + noise[i]
    return out


# ---------------------------------------------------------------- exact tuning (Eq. 1.16) and inversion
def f0_exact(u, dev: Device = DEVICE):
    """Resonance from the transcendental Eq. (1.16) with C_s << C_r:  y tan y = L_r / L_eff,
    y = pi f0 / (2 f_r).  Eq. (1.19) keeps only the pole and constant of its Laurent series."""
    from scipy.optimize import brentq

    u = np.atleast_1d(np.asarray(u, float))
    rhs = dev.L_r / L_eff(u, dev)
    y = np.array([brentq(lambda y, c=c: y * np.tan(y) - c, 1e-12, np.pi / 2 - 1e-12) for c in rhs])
    return 2 * dev.f_r * y / np.pi


def flux_from_f0(f, dev: Device = DEVICE, branch=(0.0, 0.499)):
    """Invert Eq. (1.19) on one flank: frequency -> flux (Phi0)."""
    from scipy.optimize import brentq

    f = np.atleast_1d(np.asarray(f, float))
    return np.array([brentq(lambda u, ff=ff: f0(u, dev) - ff, *branch) for ff in f])


# ---------------------------------------------------------------- large pump swings (first-harmonic balance)
def pumped_resonance_harmonics(u_dc, dphi_p, dev: Device = DEVICE, n_theta=256):
    """Exact Fourier content of f0(u_dc + dphi_p cos theta) for arbitrary pump amplitude.

    Returns (f0_bar, f1, f2): the time-averaged resonance (includes the pump-induced shift to all
    orders), and the amplitudes of the modulation at w_p and 2 w_p.  For a parametric amplifier
    pumped at ~2 f0, the coupling is g = f1/2 (reduces to (1/2)|f0'| dphi_p for small swings).
    """
    u_dc, dphi_p = np.broadcast_arrays(np.asarray(u_dc, float), np.asarray(dphi_p, float))
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    f = f0(u_dc[..., None] + dphi_p[..., None] * np.cos(th), dev)
    c = np.fft.rfft(f, axis=-1) / n_theta
    return c[..., 0].real, 2 * np.abs(c[..., 1]), 2 * np.abs(c[..., 2])
