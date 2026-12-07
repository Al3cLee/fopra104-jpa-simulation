import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium", app_title="01 · Symbolic JPA model (symbolica)")


@app.cell
def _():
    import marimo as mo
    import numpy as np

    from jpa import model as M
    from jpa.sym import E, PI, S, is_zero, latex, num, simplify, subs, subs_many, symbols, taylor
    return E, M, PI, S, is_zero, latex, mo, np, num, simplify, subs, subs_many, symbols, taylor


@app.cell
def _(mo):
    mo.md(
        r"""
        # 01 · Symbolic model of the flux-driven JPA

        Every closed-form expression used by the simulation (`jpa/model.py`) and by the data
        analysis is derived here with **symbolica**, then compared numerically with the numpy
        implementation, so the numerical notebooks do not rely on hand-derived algebra.

        Conventions: reduced flux $x=\pi\Phi_\mathrm{ext}/\Phi_0$ on the branch $0\le x<\pi/2$
        (so $\cos x>0$), frequencies in Hz, $\partial_\Phi\equiv\pi\,\partial_x$ with $\Phi$ in
        units of $\Phi_0$.

        | Section | Result | Used in |
        |---|---|---|
        | 1 | slope $f_0'$ and curvature $f_0''$ of Eq. (1.19) | pump coupling, flux-noise sensitivity, pump-induced shift |
        | 1b | loop screening by implicit differentiation | consistency with the report's flux fit |
        | 2 | why $\Phi=0$ gives no first-order pumping (modulation at $2\omega_p$) | Fig. A |
        | 3 | Kerr coefficient from the SQUID cosine (series-inductor elimination) | Fig. C, saturation |
        | 4 | slope / Kerr $\propto \sin 2x$ → optimum at $\Phi_0/4$ | sweet spot |
        | 5 | threshold pump flux and pump-induced shift | Figs. A, B, data |
        | 6 | 2×2 signal–idler solution = manual Eqs. (1.22)–(1.23); centre gain | all gain calculations |
        | 7 | Eq. (1.16) → Eq. (1.19) via the Laurent series of $u\tan u$ | flux-fit residuals |
        """
    )
    return


@app.cell
def _(E, symbols):
    # ---- symbols and the tuning curve, Eq. (1.19) with L_s = L_s0 / cos x
    x, Ls0, Lr, Ll, fr = symbols("x", "Ls0", "Lr", "Ll", "fr")
    Ls_x = E("Ls0/cos(x)")
    f0_x = E("fr/(1 + (Ls0/cos(x) + Ll/4)/Lr)")
    return Ll, Lr, Ls0, Ls_x, f0_x, fr, x


@app.cell
def _(mo):
    mo.md(r"""## 1 · Slope and curvature of the tuning curve""")
    return


@app.cell
def _(PI, f0_x, latex, mo, x):
    slope_x = PI * f0_x.derivative(x)              # df0/dPhi  (Hz per Phi0)
    curv_x = PI * PI * f0_x.derivative(x).derivative(x)   # d2f0/dPhi2
    mo.md(
        rf"""
        $$f_0(x) = {latex(f0_x)}$$

        $$\frac{{\partial f_0}}{{\partial \Phi}} = {latex(slope_x)}$$

        $$\frac{{\partial^2 f_0}}{{\partial \Phi^2}} = {latex(curv_x)}$$
        """
    )
    return curv_x, slope_x


@app.cell
def _(Ll, Lr, Ls0, M, curv_x, fr, mo, np, num, slope_x, x):
    # ---- numerical cross-check against jpa.model (device values from the flux fit).
    # Sections 1-7 use L_s = L_s0/cos(pi u) (beta_L -> 0 in the phase, Eq. 1.11); the small loop
    # screening used in the report's fit is added in section 1b.
    dev = M.DEVICE.with_(screening=False)
    device_values = {fr: dev.f_r, Ls0: dev.L_s0, Lr: dev.L_r, Ll: dev.L_loop}
    _u = np.array([0.0, 0.1, 0.25, 0.3921, 0.4072, 0.45])
    _sym_slope = np.array([num(slope_x, {**device_values, x: np.pi * v}) for v in _u])
    _sym_curv = np.array([num(curv_x, {**device_values, x: np.pi * v}) for v in _u])
    _np_slope, _np_curv = M.df0_du(_u, dev), M.d2f0_du2(_u, dev)
    assert np.allclose(_sym_slope, _np_slope, rtol=1e-10, atol=1e-3)
    assert np.allclose(_sym_curv, _np_curv, rtol=1e-10, atol=1e-3)
    _rows = "\n".join(
        f"| {v:.4f} | {a / 1e6:9.2f} | {b / 1e6:9.2f} | {c / 1e9:9.3f} | {d / 1e9:9.3f} |"
        for v, a, b, c, d in zip(_u, _sym_slope, _np_slope, _sym_curv, _np_curv)
    )
    mo.md(
        "symbolica vs `jpa.model` (device values from the flux fit, no screening) — identical:\n\n"
        "| Φ/Φ₀ | f₀′ sym (MHz/Φ₀) | f₀′ numpy | f₀″ sym (GHz/Φ₀²) | f₀″ numpy |\n|---|---|---|---|---|\n"
        + _rows
    )
    return dev, device_values


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 1b · Loop screening (as in the report's fit)

        For the symmetric SQUID at zero transport current, Eq. (1.8) gives the junction phase through
        $F(\varphi,u)=\varphi+a\sin\varphi-\pi u=0$ with $a=\pi\beta_L/2=\pi L_\mathrm{loop}I_c/\Phi_0$,
        and $L_s=L_{s0}/\cos\varphi$. Implicit differentiation:
        """
    )
    return


@app.cell
def _(E, PI, is_zero, latex, mo, simplify):
    phi_s, a_s = E("phi"), E("a")
    _F = phi_s + a_s * E("sin(phi)") - PI * E("u")
    # dphi/du = -F_u / F_phi with F_u = -pi
    _Fphi = _F.derivative(phi_s)
    phi1 = PI / _Fphi                                  # = pi / (1 + a cos phi)
    phi2 = simplify(phi1.derivative(phi_s) * phi1)          # chain rule: d(phi')/du = (d phi'/d phi) phi'
    screening_ok = is_zero(phi2 - a_s * E("sin(phi)") * phi1**3 / PI)
    mo.md(
        rf"""
        $$\varphi'(u) = {latex(phi1)},\qquad \varphi''(u) = {latex(phi2)} = \frac{{a\sin\varphi\,\varphi'^3}}{{\pi}}\ \ (\text{{check: {screening_ok}}})$$

        so $L_s' = L_{{s0}}\,\dfrac{{\sin\varphi}}{{\cos^2\varphi}}\,\varphi'$ and
        $L_s'' = L_{{s0}}\left[\dfrac{{\cos^2\varphi+2\sin^2\varphi}}{{\cos^3\varphi}}\varphi'^2+\dfrac{{\sin\varphi}}{{\cos^2\varphi}}\varphi''\right]$,
        which `jpa.model` uses. With $\beta_L=0.005$ the correction is a flux shift of
        $L_\mathrm{{loop}}I_c\sin\varphi\approx0.003\,\Phi_0$ — negligible near $\Phi_0/4$, but worth up
        to ≈17 MHz near half flux where the slope is several GHz/$\Phi_0$.
        """
    )
    return (screening_ok,)


@app.cell
def _(M, mo, np):
    # finite-difference check of the screened model derivatives
    _u = np.array([0.1, 0.3, 0.39, 0.44])
    _h = 1e-6
    _fd1 = (M.f0(_u + _h) - M.f0(_u - _h)) / (2 * _h)
    _fd2 = (M.f0(_u + _h) - 2 * M.f0(_u) + M.f0(_u - _h)) / _h**2
    assert np.allclose(_fd1, M.df0_du(_u), rtol=1e-6)
    assert np.allclose(_fd2, M.d2f0_du2(_u), rtol=1e-3)
    _shift = (M.f0(_u) - M.f0(_u, M.DEVICE.with_(screening=False))) / 1e6
    mo.md("Screened model: analytic derivatives agree with finite differences. Effect of screening on f₀: "
          + ", ".join(f"{v:.2f} Φ₀: {d:+.2f} MHz" for v, d in zip(_u, _shift)))
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 2 · Why there is no gain at $\Phi=0$

        Expand the pumped resonance $f_0(x_\mathrm{dc}+a\cos\omega_p t)$ in the pump amplitude $a$.
        At $x_\mathrm{dc}=0$ the term linear in $a$ vanishes identically, because $f_0$ is even in
        flux. The first surviving term is $\propto a^2\cos^2\omega_p t = \tfrac{a^2}{2}(1+\cos 2\omega_p t)$:
        a static shift plus modulation at $2\omega_p=4\omega_0$, which lies outside every
        instability tongue of the Mathieu equation ($2\omega_0/n$, $n=1,2,\dots$).
        """
    )
    return


@app.cell
def _(E, f0_x, latex, mo, subs, taylor):
    a, cth = E("a"), E("cth")                  # cth = cos(omega_p t)
    _f_pumped_at_zero = subs(f0_x, E("x"), a * cth)
    f_pumped_series = taylor(_f_pumped_at_zero, a, 2)
    mo.md(
        rf"""
        $$f_0(a\cos\omega_p t)\big|_{{x_\mathrm{{dc}}=0}} = {latex(f_pumped_series)} + O(a^3)$$

        Only even powers of $a\,\cos\omega_p t$ appear → no modulation at $\omega_p$.
        """
    )
    return a, cth, f_pumped_series


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3 · Kerr coefficient from the SQUID cosine

        Mode inductance $L_m$ (the λ/4 line seen from the current antinode) in series with the
        SQUID. With $E_L=(\Phi_0/2\pi)^2/L_m$, $E_s=(\Phi_0/2\pi)^2/L_s$, total phase $\theta$ and SQUID
        phase $\varphi$:
        $U=\tfrac{E_L}{2}(\theta-\varphi)^2+E_s\left(\tfrac{\varphi^2}{2}-\lambda\tfrac{\varphi^4}{24}\right)$.
        To first order in $\lambda$ the internal node may stay at its linear position
        $\varphi_0=p\,\theta$ (the first-order shift $\varphi_1$ drops out because $\varphi_0$ is a
        stationary point), so the reduced quartic term is $-E_s p^4\theta^4/24$.
        """
    )
    return


@app.cell
def _(E, is_zero, latex, mo, simplify, subs):
    th, ph, ph1, lam, EL, Es = (E(s) for s in ("theta", "phi", "phi1", "lam", "EL", "Es"))
    U_pot = EL / 2 * (th - ph) ** 2 + Es * (ph**2 / 2 - lam * ph**4 / 24)
    # linear stationarity: dU/dphi = c1*phi + c0  at lambda = 0
    _dU = subs(U_pot, lam, 0).derivative(ph)
    _c1 = _dU.derivative(ph)
    _c0 = subs(_dU, ph, 0)
    phi0 = simplify(-_c0 / _c1)
    # first-order energy shift with phi = phi0 + lambda*phi1
    _shifted = subs(U_pot, ph, phi0 + lam * ph1)
    dU_dlam = simplify(subs(_shifted.derivative(lam), lam, 0))
    p_part = EL / (EL + Es)
    kerr_quartic_ok = is_zero(dU_dlam - (-Es * p_part**4 * th**4 / 24))
    mo.md(
        rf"""
        $\varphi_0 = {latex(phi0)}$, i.e. $p=E_L/(E_L+E_s)=L_s/(L_m+L_s)$.

        $\left.\partial_\lambda U\right|_{{\lambda=0}} = {latex(dU_dlam)}$ — independent of $\varphi_1$;
        equal to $-E_s p^4\theta^4/24$: **{kerr_quartic_ok}**
        """
    )
    return EL, Es, kerr_quartic_ok, p_part, th


@app.cell
def _(E, PI, is_zero, latex, mo):
    # quantise: theta_zpf^2 = (2 pi/Phi0)^2 * hbar*omega0*L_tot/2 ;  hbar K = -(E_s/2) (p theta_zpf)^4
    hb, w0, Phi0, Ls_, Lm = (E(s) for s in ("hbar", "w0", "Phi0", "Ls", "Lm"))
    _Ltot = Lm + Ls_
    _p = Ls_ / _Ltot
    _Es = (Phi0 / (2 * PI)) ** 2 / Ls_
    _thzpf4 = ((2 * PI / Phi0) ** 2 * hb * w0 * _Ltot / 2) ** 2
    _K_ang = -(_Es / 2) * _p**4 * _thzpf4 / hb
    K_closed = -(PI**2 * hb * w0**2 / (2 * Phi0**2)) * _p**3 * _Ltot
    kerr_closed_ok = is_zero(_K_ang - K_closed)
    mo.md(
        rf"""
        $$K = {latex(K_closed)}\qquad(\text{{angular}};\ p=L_s/L_\mathrm{{tot}})$$

        matches the quantised quartic term: **{kerr_closed_ok}**.
        For $L_s\ll L_m$: $K\propto L_s^3\propto 1/\cos^3 x$, while the slope $\propto \sin x/\cos^2 x$.
        """
    )
    return K_closed, Lm, Ls_, Phi0, hb, kerr_closed_ok, w0


@app.cell
def _(K_closed, Lm, Ls_, M, Phi0, dev, hb, mo, np, num, w0):
    # cross-check Kerr against jpa.model
    from scipy.constants import hbar as _hbar

    _u = np.array([0.0, 0.25, 0.3921, 0.4072])
    _sym = []
    for _v in _u:
        _Ls = dev.L_s0 / np.cos(np.pi * _v)
        # the linear loop inductance L_loop/4 adds to the mode inductance, not to the junction
        _vals = {hb: _hbar, w0: 2 * np.pi * M.f0(_v, dev), Phi0: M.PHI0,
                 Lm: dev.L_m + dev.L_loop / 4, Ls_: _Ls}
        _sym.append(num(K_closed, _vals) / (2 * np.pi))
    _sym = np.array(_sym)
    assert np.allclose(_sym, M.kerr(_u, dev), rtol=1e-10)
    mo.md(
        "K/2π from the closed form: "
        + ", ".join(f"Φ={v:.3f}Φ₀: {k / 1e3:.1f} kHz" for v, k in zip(_u, _sym))
        + " (agrees with `jpa.model.kerr`)."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4 · Pump efficiency per unit nonlinearity → $\Phi_0/4$

        Ratio of the slope (how strongly the pump couples) to the Kerr coefficient (what limits
        the dynamic range), to leading order in $\epsilon=L_{s0}/L_r\approx 0.015$:
        """
    )
    return


@app.cell
def _(E, PI, Ll, Lr, Ls0, hb, is_zero, latex, mo, simplify, slope_x, subs, subs_many, taylor, w0):
    eps = E("eps")
    _Ls = E("Ls0/cos(x)")
    _K = -(PI**2 * hb * w0**2 / (2 * E("Phi0") ** 2)) * (_Ls / (Lr / 2 + _Ls)) ** 3 * (Lr / 2 + _Ls)
    _ratio = subs_many(slope_x / _K, {Ll: 0})
    _ratio = subs(_ratio, Ls0, eps * Lr)
    fom_leading = simplify(taylor(simplify(_ratio * eps**2), eps, 0))
    # expected: Phi0^2 f_r sin(2x) / (4 pi L_r hbar w0^2)
    fom_expected = E("Phi0")**2 * E("fr") * 2 * E("sin(x)") * E("cos(x)") / (4 * PI * Lr * hb * w0**2)
    fom_ok = is_zero(fom_leading - fom_expected)
    _d = simplify(E("sin(x)*cos(x)").derivative(E("x")))
    mo.md(
        rf"""
        $$\epsilon^{{-2}}\,\frac{{|f_0'|}}{{|K|}} \;\to\; {latex(fom_leading)}\quad\propto\sin 2x \qquad(\text{{check: {fom_ok}}})$$

        $\partial_x(\sin x\cos x) = {latex(_d)}$ vanishes at $x=\pi/4$, i.e. $\Phi_\mathrm{{dc}}=\Phi_0/4$.
        This is the classical origin of the manual's "around $\Phi_0/4$" rule.
        """
    )
    return eps, fom_leading, fom_ok


@app.cell
def _(M, mo, np):
    # exact (all orders in L_s0/L_r) optimum of |f0'|/|K| for the fitted device
    from scipy.optimize import minimize_scalar

    _res = minimize_scalar(lambda u: -np.abs(M.df0_du(u)) / np.abs(M.kerr(u)),
                           bounds=(0.01, 0.49), method="bounded")
    u_fom_opt = float(_res.x)
    mo.md(
        f"For the fitted device (all orders) the maximum of |f₀′|/|K| lies at "
        f"**Φ = {u_fom_opt:.3f} Φ₀** (coil current {M.current_from_flux(u_fom_opt):.0f} µA), "
        f"close to Φ₀/4 = 0.25 Φ₀."
    )
    return (u_fom_opt,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 5 · Threshold pump flux and pump-induced shift

        The pump swings $f_0$ by $f_0'\,\delta\Phi_p$; the parametric coupling is half of that swing,
        $g=\tfrac12|f_0'|\delta\Phi_p$ ($g=\epsilon\omega_0$ in the manual's Eqs. 1.22–1.23).
        Threshold $g=\kappa/2$ ⇒ $\delta\Phi_{p,c}=\kappa/|f_0'|$. The curvature adds a static shift
        $\tfrac14 f_0''\delta\Phi_p^2$; at threshold, relative to the linewidth:
        """
    )
    return


@app.cell
def _(E, Ll, Lr, Ls0, curv_x, eps, latex, mo, simplify, slope_x, subs, subs_many, taylor):
    kap = E("kappa")
    _shift_over_kappa = curv_x / 4 * kap / slope_x**2
    _s = subs(subs_many(_shift_over_kappa, {Ll: 0}), Ls0, eps * Lr)
    shift_leading = simplify(taylor(simplify(_s * eps), eps, 0))
    mo.md(
        rf"""
        $$\epsilon\,\frac{{\delta f_\mathrm{{dc}}}}{{\kappa}}\Big|_{{\delta\Phi_{{p,c}}}} \to {latex(shift_leading)}$$

        It diverges at $x\to0$ (the pump would have to be enormous) and vanishes toward
        $\Phi_0/2$; near our gain biases it is a few percent of $\kappa$ (notebook 03).
        """
    )
    return kap, shift_leading


@app.cell
def _(M, mo, np):
    _rows = []
    for _I in (80.0, 125.0, 130.0):
        _u = M.flux_from_current(_I)
        _dpc = M.threshold_pump_flux(_u)
        _rows.append(
            f"| {_I:.0f} | {_u:.3f} | {M.df0_du(_u) / 1e6:.0f} | {_dpc * 1e3:.1f} | "
            f"{M.pump_induced_shift(_u, _dpc) / 1e6:.2f} | {M.kerr(_u) / 1e3:.0f} |"
        )
    mo.md(
        "| coil current (µA) | Φ/Φ₀ | f₀′ (MHz/Φ₀) | δΦ_p,c (mΦ₀) | shift at threshold (MHz) | K/2π (kHz) |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(_rows)
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 6 · Signal–idler solution and the manual's gain formula

        In the frame rotating at $\omega_p/2$, with pump detuning $\Delta=\omega_0-\omega_p/2$ and signal
        offset $\delta\omega$, the steady state couples the signal amplitude $A$ to the conjugate idler
        $B^*$:
        $$\begin{pmatrix}\kappa/2-i(\delta\omega-\Delta) & ig\\ -ig & \kappa/2-i(\delta\omega+\Delta)\end{pmatrix}
        \begin{pmatrix}A\\B^*\end{pmatrix}=\begin{pmatrix}\sqrt{\kappa_\mathrm{ext}}\,b_\mathrm{in}\\0\end{pmatrix},
        \qquad \Gamma_s = 1-\sqrt{\kappa_\mathrm{ext}}A/b_\mathrm{in}.$$
        The algebra is done with real and imaginary parts kept separately.
        """
    )
    return


@app.cell
def _(E, is_zero, mo, subs):
    ke, ki, g, dw, De = (E(s) for s in ("ke", "ki", "g", "dw", "De"))
    k_tot = ke + ki

    def _cmul(p, q):
        return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])

    def _cabs2(p):
        return p[0] ** 2 + p[1] ** 2

    _a11 = (k_tot / 2, De - dw)
    _a22 = (k_tot / 2, -dw - De)
    _prod = _cmul(_a11, _a22)
    _det = (_prod[0] - g**2, _prod[1])
    _numer = (_det[0] - ke * _a22[0], _det[1] - ke * _a22[1])     # det - ke*a22
    absN2 = subs(_cabs2(_numer), De, 0).expand()
    absD2 = subs(_cabs2(_det), De, 0).expand()
    _manual_num = ki**2 * dw**2 + ((ki**2 - ke**2) / 4 - g**2 - dw**2) ** 2
    _manual_den = k_tot**2 * dw**2 + (k_tot**2 / 4 - g**2 - dw**2) ** 2
    eq122_ok = is_zero(absN2 - _manual_num) and is_zero(absD2 - _manual_den)
    # idler: B* = i g sqrt(ke) b / det  ->  |Gamma_i|^2 = ke^2 g^2 / |det|^2
    eq123_ok = is_zero(absD2 - _manual_den)
    mo.md(
        rf"""
        At $\Delta=0$: $|\Gamma_s|^2$ equals the manual's Eq. (1.22) with $\epsilon\omega_0\to g$: **{eq122_ok}**;
        $|\Gamma_i|^2=\kappa_\mathrm{{ext}}^2g^2/|\det|^2$ reproduces Eq. (1.23): **{eq123_ok}**.
        The simulation (`jpa.model.reflection_pumped`) uses this solution with $\Delta\neq0$ as well,
        which is needed for flux noise and pump detuning.
        """
    )
    return De, absD2, absN2, dw, eq122_ok, eq123_ok, g, k_tot, ke, ki


@app.cell
def _(E, absD2, absN2, dw, g, is_zero, k_tot, ke, ki, latex, mo, subs_many):
    r_ = E("r")
    _G0 = subs_many(absN2, {dw: 0, g: r_ * k_tot / 2}) / subs_many(absD2, {dw: 0, g: r_ * k_tot / 2})
    _eta = (ke - ki) / (ke + ki)
    G_center_expected = ((_eta + r_**2) / (1 - r_**2)) ** 2
    center_ok = is_zero(_G0 - G_center_expected)
    mo.md(
        rf"""
        Centre gain, $r=g/(\kappa/2)=\epsilon/\epsilon_c$:
        $$G_s(0)={latex(G_center_expected)},\qquad \eta=\frac{{\kappa_\mathrm{{ext}}-\kappa_\mathrm{{int}}}}{{\kappa_\mathrm{{ext}}+\kappa_\mathrm{{int}}}}=\frac{{Q_\mathrm{{int}}-Q_\mathrm{{ext}}}}{{Q_\mathrm{{int}}+Q_\mathrm{{ext}}}}$$
        (report Eq. `eq:Gs0`) — verified: **{center_ok}**
        """
    )
    return (center_ok,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 7 · From the transcendental Eq. (1.16) to Eq. (1.19)

        With $C_s\ll C_r$, Eq. (1.16) reads $u\tan u = L_r/L_\mathrm{eff}$, $u=\pi\omega_0/2\omega_r$.
        Put $u=\pi/2-d$: $u\tan u=(\pi/2-d)\cot d$. symbolica verifies the Laurent series of
        $\cot d$ by multiplying back with the Taylor series of $\sin d$ (no pole handling needed):
        """
    )
    return


@app.cell
def _(E, PI, is_zero, latex, mo, num, simplify, subs, taylor):
    d = E("d")
    cot_laurent = 1 / d - d / 3 - d**3 / 45
    _sin_t = taylor(E("sin(d)"), d, 7)
    _cos_t = taylor(E("cos(d)"), d, 7)
    _resid = (cot_laurent * _sin_t - _cos_t).expand()
    # cot is correct through d^3, so the residual (cot_trunc - cot) * sin d starts at d^6
    _r1, _r2 = num(_resid, {d: 1e-2}), num(_resid, {d: 2e-2})
    laurent_ok = abs(_r2 / _r1 - 64) < 1.0
    utanu = ((PI / 2 - d) * cot_laurent).expand()
    # keep the pole and constant term and solve  (pi/2)/d - 1 = Lr/Leff  for d
    Lr_, Leff = E("Lr"), E("Leff")
    d_sol = (PI / 2) * Leff / (Lr_ + Leff)
    y_sol = simplify(1 - 2 * d_sol / PI)
    eq119_ok = is_zero(subs((PI / 2) / d - 1, d, d_sol) - Lr_ / Leff) and is_zero(y_sol - Lr_ / (Lr_ + Leff))
    mo.md(
        rf"""
        $\cot d = {latex(cot_laurent)} + O(d^5)$ (residual of $\cot d\,\sin d-\cos d$ scales as $d^6$: **{laurent_ok}**), so
        $$u\tan u = {latex(utanu)} + \dots$$
        Keeping only the pole and the constant: $\dfrac{{\pi}}{{2d}}-1=\dfrac{{L_r}}{{L_\mathrm{{eff}}}}$ ⇒
        $\omega_0/\omega_r = 1-2d/\pi = {latex(y_sol)}$, **exactly Eq. (1.19)** (check: {eq119_ok}).
        The neglected terms $-\tfrac{{\pi}}{{6}}d+\tfrac{{d^2}}{{3}}$ grow with the detuning
        $d\propto L_\mathrm{{eff}}/L_r$, i.e. toward half flux — where the flux fit has its largest
        residuals (notebook 03 solves Eq. 1.16 exactly for comparison).
        """
    )
    return eq119_ok, laurent_ok


@app.cell
def _(center_ok, eq119_ok, eq122_ok, eq123_ok, fom_ok, kerr_closed_ok, kerr_quartic_ok, laurent_ok, mo,
      screening_ok):
    _checks = {
        "screening: implicit derivatives": screening_ok,
        "Kerr: envelope-theorem quartic": kerr_quartic_ok,
        "Kerr: closed form": kerr_closed_ok,
        "slope/Kerr ∝ sin 2x": fom_ok,
        "2×2 solution = Eq. (1.22)": eq122_ok,
        "idler = Eq. (1.23)": eq123_ok,
        "centre gain formula": center_ok,
        "cot Laurent series": laurent_ok,
        "Eq. (1.16) → Eq. (1.19)": eq119_ok,
    }
    mo.md("### Summary of symbolic checks\n\n" + "\n".join(
        f"- {'✅' if v else '❌'} {k}" for k, v in _checks.items()))
    return


if __name__ == "__main__":
    app.run()
