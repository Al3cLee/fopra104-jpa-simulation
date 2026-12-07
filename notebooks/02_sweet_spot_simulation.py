import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium", app_title="02 · Sweet-spot simulations")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    from jpa import dynamics as Dy
    from jpa import model as M
    from jpa import style
    from jpa.paths import FIG_DIR

    style.apply()
    return Dy, FIG_DIR, M, mo, np, plt, style


@app.cell
def _(mo):
    mo.md(
        r"""
        # 02 · Where should a flux-driven JPA be biased? — classical simulations

        The report's introduction lists four effects that compete when the bias $\Phi_\mathrm{dc}$ is
        chosen: the pump needs a slope to couple at all; flux noise, saturation (smaller
        $I_\mathrm{s,max}$, larger Kerr) and the pump-induced shift grow toward $\Phi_0/2$. This notebook
        reproduces each effect from a classical model, using the device parameters fitted in the
        report ($f_r$, $I_c$, $L_r$, $L_\mathrm{loop}$) and the loss rates of the measured pump-off dip
        (notebook 03).

        | Figure | Model | Shows |
        |---|---|---|
        | **A** | lab-frame parametric Duffing oscillator, full $f_0(\Phi(t))$, no RWA | no gain at $\Phi=0$ for any pump; gain ordering with slope |
        | **B** | exact signal–idler steady state + slow flux noise | gain fluctuations: robust near $\Phi_0/4$, fragile toward $\Phi_0/2$ |
        | **C** | rotating-frame Kerr-parametric oscillator | 1 dB compression point falls as $1/|K|\propto\cos^3$ |
        | **D** | combination | the bias window, with the measured operating points |

        Fair-comparison rules: the pump frequency is always re-tuned to the (time-averaged)
        resonance, and in B–D the pump amplitude is set at every bias to give the same nominal gain.
        """
    )
    return


@app.cell
def _(M, mo):
    dev = M.DEVICE
    op_flux = {I: float(M.flux_from_current(I)) for I in (80.0, 125.0, 130.0)}
    mo.md(
        f"Device: f_r = {dev.f_r / 1e9:.4f} GHz, I_c = {dev.I_c * 1e6:.3f} µA, "
        f"L_s0/L_r = {dev.L_s0 / dev.L_r:.4f}, κ_ext/2π = {dev.kappa_ext / 1e6:.1f} MHz, "
        f"κ_int/2π = {dev.kappa_int / 1e6:.1f} MHz.  Operating points: "
        + ", ".join(f"{I:.0f} µA → {u:.3f} Φ₀" for I, u in op_flux.items())
    )
    return dev, op_flux


@app.cell
def _(mo):
    mo.md(
        r"""
        ## A · No gain at $\Phi=0$, gain set by the slope elsewhere

        $\ddot x+\kappa\dot x+\omega_0^2(\Phi(t))\,x+\beta(\Phi(t))\,x^3 = 2\sqrt{\kappa_\mathrm{ext}}\,\omega_0\,u_\mathrm{in}$,
        $\Phi(t)=\Phi_\mathrm{dc}+\delta\Phi_p\cos\omega_p t$, with $\omega_0(\Phi)$ from Eq. (1.19) evaluated
        exactly at every time step and $\beta=\tfrac43\omega_0^2K$. A weak tone at
        $\omega_p/2+0.2\kappa$ is reflected; the gain is read out by least-squares demodulation of
        $u_\mathrm{out}=u_\mathrm{in}-(\sqrt{\kappa_\mathrm{ext}}/\omega_0)\dot x$ and is referenced to the
        off-resonant baseline. Lines: the rotating-wave prediction with $g=\tfrac12|f_0'|\delta\Phi_p$.
        *(≈1 min to run.)*
        """
    )
    return


@app.cell
def _(Dy, M, np):
    fig_a_biases = np.array([0.0, 0.10, 0.25, float(M.flux_from_current(125.0))])
    fig_a_signal_offset = 0.08                       # signal at w_p/2 + 0.08 kappa
    _common = np.geomspace(1e-3, 0.3, 12)
    fig_a_grids = []
    for _u in fig_a_biases:
        _extra = []
        if _u > 0:
            _c = M.threshold_pump_flux(_u)
            _extra = [f * _c for f in (0.5, 0.7, 0.8, 0.88, 0.93, 0.96, 1.05, 1.2) if f * _c < 0.32]
        fig_a_grids.append(np.unique(np.r_[_common, _extra]))
    _U = np.concatenate([np.full(len(_g), _u) for _u, _g in zip(fig_a_biases, fig_a_grids)])
    _P = np.concatenate(fig_a_grids)
    _lab = Dy.lab_frame_gain(_U, _P, detuning_in_kappa=fig_a_signal_offset, settle_in_kappa=220.0,
                             steps_per_period=32, window_in_beats=1.0)
    _split = np.cumsum([len(_g) for _g in fig_a_grids])[:-1]
    lab_gain = np.split(_lab["gain"], _split)
    lab_conv = np.split(_lab["convergence"], _split)
    lab_fpump = np.split(_lab["f_pump"], _split)
    lab_osc = np.split(_lab["oscillating"], _split)
    return fig_a_biases, fig_a_grids, fig_a_signal_offset, lab_conv, lab_fpump, lab_gain, lab_osc


@app.cell
def _(FIG_DIR, M, dev, fig_a_biases, fig_a_grids, fig_a_signal_offset, lab_conv, lab_fpump, lab_gain,
      lab_osc, np, plt, style):
    _colors = [style.GREY, style.GREEN, style.BLUE, style.ORANGE]
    fig_a, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.8), layout="constrained")
    for _i, (_u, _c) in enumerate(zip(fig_a_biases, _colors)):
        _p, _G = fig_a_grids[_i], lab_gain[_i]
        _above = lab_osc[_i]
        _lbl = rf"$\Phi_\mathrm{{dc}}$ = {_u:.3f} $\Phi_0$" + (" (125 µA)" if _i == 3 else "")
        _ax1.plot(_p[~_above], 10 * np.log10(_G[~_above]), "o", ms=3.2, mfc="white", mec=_c, mew=.9, label=_lbl)
        _ax1.plot(_p[_above], np.full(_above.sum(), 22.5), "x", ms=4, color=_c)
        # rotating-wave prediction, pump at twice the time-averaged resonance (Delta = 0)
        _dense = np.geomspace(1e-3, 0.3, 500)
        _g = M.pump_coupling(_u, _dense)
        _fp2 = np.interp(_dense, _p, lab_fpump[_i]) / 2
        _gs, _ = M.reflection_pumped(_fp2 + fig_a_signal_offset * dev.kappa, _fp2, dev.kappa_ext,
                                     dev.kappa_int, _fp2, _g)
        _st = M.instability_rate(_g, 0.0, dev.kappa) < 0
        _ax1.plot(_dense[_st], 10 * np.log10(np.abs(_gs[_st]) ** 2), "-", color=_c, lw=.9)
        if _u > 0:
            _ax1.axvline(M.threshold_pump_flux(_u), color=_c, ls=":", lw=.8)
    _ax1.set(xscale="log", xlabel=r"pump flux amplitude $\delta\Phi_p$ ($\Phi_0$)",
             ylabel="signal gain (dB, vs baseline)", ylim=(-4, 24), xlim=(8e-4, 0.35))
    _ax1.text(0.985, 0.80, "o  lab-frame simulation\n—  rotating-wave theory\n" + r"×  self-oscillation at $\omega_p/2$" + "\n    (above threshold)",
              transform=_ax1.transAxes, ha="right", va="top", fontsize=6.3)
    _ax1.legend(loc="upper left", fontsize=6.3, bbox_to_anchor=(0.0, 0.83))
    style.tag(_ax1, "a")

    # (b) harmonic content of the pumped resonance: the first harmonic needs a slope
    _ub = np.linspace(0, 0.44, 300)
    _th = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    for _dphi, _ls in ((0.01, "-"), (0.05, "--")):
        _f = M.f0(_ub[:, None] + _dphi * np.cos(_th)[None, :])
        _cc = np.fft.rfft(_f, axis=1) / len(_th) * 2
        _ax2.semilogy(_ub, np.abs(_cc[:, 1]) / 1e6, _ls, color=style.BLUE,
                      label=rf"at $\omega_p$, $\delta\Phi_p$ = {_dphi} $\Phi_0$")
        _ax2.semilogy(_ub, np.abs(_cc[:, 2]) / 1e6, _ls, color=style.ORANGE,
                      label=rf"at $2\omega_p$, $\delta\Phi_p$ = {_dphi} $\Phi_0$")
    _ax2.set(xlabel=r"bias $\Phi_\mathrm{dc}$ ($\Phi_0$)", ylabel=r"amplitude of $f_0$ modulation (MHz)",
             ylim=(1e-3, 3e3))
    _ax2.axhline(dev.kappa / 1e6, color="k", lw=.6, ls=":")
    _ax2.text(0.005, dev.kappa / 1e6 * 1.35, r"$\kappa$: threshold for the $\omega_p$ component", fontsize=6.3)
    _ax2.legend(fontsize=6, loc="lower right")
    style.tag(_ax2, "b")
    fig_a.savefig(FIG_DIR / "figA_no_gain_at_zero_flux.pdf")
    fig_a.savefig(FIG_DIR / "figA_no_gain_at_zero_flux.png")
    fig_a
    return (fig_a,)


@app.cell
def _(M, fig_a_biases, fig_a_grids, lab_gain, lab_osc, mo, np):
    _pgrid = fig_a_grids[0]
    _g0 = 10 * np.log10(lab_gain[0])
    _gmax = [np.nanmax(10 * np.log10(np.where(~_o, _g, np.nan)))
             for _o, _g in zip(lab_osc[1:], lab_gain[1:])]
    _onset = [_p[_o].min() if _o.any() else np.nan for _p, _o in zip(fig_a_grids[1:], lab_osc[1:])]
    _ratio = M.threshold_pump_flux(fig_a_biases[1]) / M.threshold_pump_flux(fig_a_biases[3])
    mo.md(
        f"""
        **Reading Fig. A.** At Φ_dc = 0 the reflected signal stays at the passive level
        ({_g0.min():.2f} … {_g0.max():.2f} dB) for every pump amplitude up to
        {_pgrid[-1]:.2f} Φ₀: the first harmonic of the frequency modulation vanishes [panel (b),
        blue at Φ = 0] and only the 2ω_p component survives, which is not parametrically resonant.
        Away from zero flux the pump flux needed for a given gain scales as 1/|f₀′|: the threshold
        δΦ_p,c = κ/|f₀′| (dotted) is {_ratio:.0f}× smaller at the 125 µA bias than at 0.10 Φ₀.
        Largest sub-threshold gains sampled: {", ".join(f"{_x:.1f} dB" for _x in _gmax)} (0.10 Φ₀, Φ₀/4, 125 µA).
        The lab-frame points follow the rotating-wave curves; deviations at large δΦ_p come from the
        higher Taylor terms of f₀(Φ) that the RWA coupling g = ½|f₀′|δΦ_p neglects. Above threshold
        (×; first detected at δΦ_p = {", ".join(f"{_x:.3f}" for _x in _onset)} Φ₀) the resonator
        radiates at ω_p/2 without any input there: it has become the parametric oscillator, and the
        output no longer is a linear copy of the input.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## B · Flux noise: how stable is the gain?

        At each bias the pump is set for the same nominal centre gain; a slow flux offset
        $\delta\Phi_n$ (from coil-current noise, drift, or ambient field) then detunes the resonance
        by $\approx f_0'\delta\Phi_n$ and changes the coupling through $f_0'(\Phi_\mathrm{dc}+\delta\Phi_n)$.
        The gain is computed from the exact signal–idler steady state (adiabatic, valid for noise
        slower than $1/\kappa\approx5\,$ns). Adjust the noise level and target gain:
        """
    )
    return


@app.cell
def _(mo):
    sigma_slider = mo.ui.dropdown(
        options={"3e-5 Φ₀ (≈10 nA)": 3e-5, "1e-4 Φ₀ (≈33 nA)": 1e-4, "3e-4 Φ₀ (≈0.1 µA)": 3e-4,
                 "1e-3 Φ₀ (≈0.33 µA)": 1e-3, "3e-3 Φ₀ (≈1 µA)": 3e-3},
        value="1e-3 Φ₀ (≈0.33 µA)", label="rms flux noise σ_Φ")
    gain_slider = mo.ui.slider(start=10, stop=25, step=1, value=15, label="nominal gain (dB)")
    mo.hstack([sigma_slider, gain_slider])
    return gain_slider, sigma_slider


@app.cell
def _(M, dev, gain_slider, np, sigma_slider):
    sigma_phi = float(sigma_slider.value)
    G_target_dB = float(gain_slider.value)
    rng = np.random.default_rng(2026)
    noise_u = np.linspace(0.03, 0.47, 89)
    _n = 4000
    _delta = rng.normal(0.0, sigma_phi, _n)
    _G, _un, noise_dphi_p = M.gain_with_flux_offset(noise_u[:, None], _delta[None, :], G_target_dB, dev)
    _GdB = 10 * np.log10(_G)
    noise_pct = np.nanpercentile(_GdB, [5, 25, 50, 75, 95], axis=1)
    noise_unstable = _un.mean(axis=1)
    noise_dphi_p = noise_dphi_p[:, 0]
    # time traces with Ornstein-Uhlenbeck noise (tau_c = 1 ms), same realisation for every bias
    trace_t = np.arange(4000) * 2e-5                    # s
    trace_noise = M.ornstein_uhlenbeck(len(trace_t), 2e-5, 1e-3, sigma_phi, rng)
    trace_biases = [0.10, 0.25, float(M.flux_from_current(125.0)), 0.45]
    trace_gain = [10 * np.log10(M.gain_with_flux_offset(np.full_like(trace_noise, _u), trace_noise,
                                                         G_target_dB, dev)[0]) for _u in trace_biases]
    return (G_target_dB, noise_dphi_p, noise_pct, noise_u, noise_unstable, sigma_phi,
            trace_biases, trace_gain, trace_t)


@app.cell
def _(FIG_DIR, G_target_dB, M, noise_dphi_p, noise_pct, noise_u, noise_unstable, op_flux,
      plt, sigma_phi, style, trace_biases, trace_gain, trace_t):
    fig_b, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.7), layout="constrained",
                                       gridspec_kw=dict(width_ratios=[1, 1.25]))
    _cols = [style.GREEN, style.BLUE, style.ORANGE, style.RED]
    for _u, _g, _c in list(zip(trace_biases, trace_gain, _cols))[::-1]:
        _ax1.plot(trace_t * 1e3, _g, color=_c, lw=.7, alpha=.55 if _u > 0.44 else 1.0,
                  label=rf"{_u:.3f} $\Phi_0$")
    _ax1.set(xlabel="time (ms)", ylabel="gain (dB)", ylim=(G_target_dB - 12, G_target_dB + 3))
    _ax1.legend(ncol=2, fontsize=6.5, loc="lower left")
    _ax1.set_title(rf"illustrative slow flux noise: $\sigma_\Phi$ = {sigma_phi:.0e} $\Phi_0$, $\tau_c$ = 1 ms", fontsize=7)
    style.tag(_ax1, "a")

    _ax2.fill_between(noise_u, noise_pct[0], noise_pct[4], color=style.BLUE, alpha=.18, lw=0, label="5–95 %")
    _ax2.fill_between(noise_u, noise_pct[1], noise_pct[3], color=style.BLUE, alpha=.35, lw=0, label="25–75 %")
    _ax2.plot(noise_u, noise_pct[2], color=style.BLUE, label="median")
    _big = noise_dphi_p > 0.1
    if _big.any():
        _ax2.axvspan(noise_u[0], noise_u[_big][-1], color="0.85", zorder=0)
        _ax2.text(noise_u[0] + .005, G_target_dB - 11.3, "pump flux > 0.1 Φ₀\n(perturbative\npump fails)", fontsize=6)
    for _I, _u in op_flux.items():
        _ax2.axvline(_u, color=style.GREY, lw=.6, ls="--")
        _ax2.text(_u + (0.004 if _I == 130.0 else -0.004), G_target_dB + 2.4, f"{_I:.0f} µA", fontsize=5.5,
                  ha="left" if _I == 130.0 else "right", color=style.GREY)
    _ax2.set(xlabel=r"bias $\Phi_\mathrm{dc}$ ($\Phi_0$)", ylabel="gain (dB)",
             ylim=(G_target_dB - 12, G_target_dB + 3), xlim=(0, 0.48))
    _ax2.legend(fontsize=6.5, loc="lower center")
    if noise_unstable.max() > 0:
        _tw = _ax2.twinx()
        _tw.plot(noise_u, 100 * noise_unstable, color=style.RED, lw=.8)
        _tw.set_ylabel("above threshold (%)", color=style.RED)
    style.tag(_ax2, "b")
    fig_b.savefig(FIG_DIR / "figB_flux_noise_gain_spread.pdf")
    fig_b.savefig(FIG_DIR / "figB_flux_noise_gain_spread.png")
    fig_b
    return (fig_b,)


@app.cell
def _(M, mo, noise_pct, noise_u, np, sigma_phi):
    _width = noise_pct[4] - noise_pct[0]
    _ok = noise_u > 0.12
    _best = noise_u[_ok][np.argmin(_width[_ok])]
    _at = lambda u: float(np.interp(u, noise_u, _width))
    mo.md(
        f"""
        **Reading Fig. B** (σ_Φ = {sigma_phi:.0e} Φ₀). The 5–95 % gain spread is
        {_at(0.25):.2f} dB at Φ₀/4, {_at(float(M.flux_from_current(125.0))):.2f} dB at the 125 µA bias and
        {_at(0.45):.2f} dB at 0.45 Φ₀; it is smallest near **{_best:.2f} Φ₀**. Toward Φ₀/2 the
        detuning f₀′δΦ_n exceeds the gain-narrowed linewidth κ/√G and the gain collapses
        asymmetrically (downward tails). Toward zero flux the spread grows again for a different
        reason: the coupling g ∝ |f₀′| changes by a relative amount δΦ_n/Φ_dc, and the gain near
        threshold is very sensitive to g — while the required pump flux there becomes unrealistically
        large (grey). Both features follow from the same classical model.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## C · Saturation: 1 dB compression point

        $\dot a=-\tfrac{\kappa}{2}a-i(\Delta+K|a|^2)a-ig\,a^*+\sqrt{\kappa_\mathrm{ext}}\,b_\mathrm{in}e^{-i\delta\omega t}$
        with $K(\Phi_\mathrm{dc})$ from notebook 01, $\Delta=0$, $\delta\omega=0.03\kappa$, and $g$ set for the
        same nominal gain at every bias. Integrated with RK4 for a grid of input powers; the gain is
        demodulated at the signal frequency.
        """
    )
    return


@app.cell
def _(Dy, G_target_dB, np):
    comp_u = np.linspace(0.05, 0.47, 22)
    comp_P = np.arange(-165.0, -84.0, 1.0)
    comp_gain, comp_info = Dy.envelope_gain(comp_u, comp_P, G_target_dB, detuning_in_kappa=0.03)
    comp_GdB = 10 * np.log10(comp_gain)

    def _p1db(row):
        ref = row[:5].mean()
        below = np.flatnonzero(row < ref - 1)
        if not len(below):
            return np.nan
        j = below[0]
        return np.interp(ref - 1, [row[j], row[j - 1]], [comp_P[j], comp_P[j - 1]])

    comp_p1db = np.array([_p1db(_r) for _r in comp_GdB])
    return comp_GdB, comp_P, comp_info, comp_p1db, comp_u


@app.cell
def _(FIG_DIR, M, comp_GdB, comp_P, comp_p1db, comp_u, np, op_flux, plt, style):
    fig_c, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.7), layout="constrained")
    _pick = [np.argmin(np.abs(comp_u - _v)) for _v in (0.10, 0.25, 0.39, 0.45)]
    for _j, _c in zip(_pick, [style.GREEN, style.BLUE, style.ORANGE, style.RED]):
        _ax1.plot(comp_P, comp_GdB[_j], color=_c, label=rf"{comp_u[_j]:.2f} $\Phi_0$")
        if np.isfinite(comp_p1db[_j]):
            _ax1.plot(comp_p1db[_j], np.interp(comp_p1db[_j], comp_P, comp_GdB[_j]), "o", ms=3, color=_c)
    _ax1.set(xlabel="signal power at the JPA (dBm)", ylabel="gain (dB)", ylim=(-1.5, 17))
    _ax1.legend(fontsize=6.5, loc="lower left")
    style.tag(_ax1, "a")

    _ax2.plot(comp_u, comp_p1db, "o-", ms=3, color=style.BLUE, label="simulation")
    _K = np.abs(M.kerr(comp_u))
    _ref = np.nanargmin(np.abs(comp_u - 0.25))
    _ax2.plot(comp_u, comp_p1db[_ref] - 10 * np.log10(_K / _K[_ref]), "--", color=style.GREY,
              label=r"$\propto 1/|K|\propto\cos^3(\pi\Phi/\Phi_0)$")
    _tw = _ax2.twinx()
    _tw.semilogy(comp_u, _K / 1e3, color=style.ORANGE, lw=.8)
    _tw.set_ylabel("|K|/2π (kHz)", color=style.ORANGE)
    for _I, _u in op_flux.items():
        _ax2.axvline(_u, color=style.GREY, lw=.6, ls=":")
    _ax2.set(xlabel=r"bias $\Phi_\mathrm{dc}$ ($\Phi_0$)", ylabel="input 1 dB compression (dBm)")
    _ax2.legend(fontsize=6.5, loc="lower left")
    style.tag(_ax2, "b")
    fig_c.savefig(FIG_DIR / "figC_compression_vs_bias.pdf")
    fig_c.savefig(FIG_DIR / "figC_compression_vs_bias.png")
    fig_c
    return (fig_c,)


@app.cell
def _(M, comp_p1db, comp_u, mo, np, op_flux):
    _at = lambda u: float(np.interp(u, comp_u, comp_p1db))
    mo.md(
        f"""
        **Reading Fig. C.** The input 1 dB compression point drops from {_at(0.10):.0f} dBm at 0.10 Φ₀
        to {_at(0.25):.0f} dBm at Φ₀/4, {_at(op_flux[125.0]):.0f} dBm at the 125 µA bias and
        {_at(0.45):.0f} dBm at 0.45 Φ₀, tracking 1/|K| ∝ cos³(πΦ/Φ₀) (dashed). This is the
        "smaller maximum supercurrent → lower saturation power" argument of the introduction, made
        quantitative. A few femtowatts of signal already saturate the amplifier at 125 µA, which is
        far below typical VNA probe powers at the JPA unless the input line is strongly attenuated.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""## D · The bias window""")
    return


@app.cell
def _(FIG_DIR, M, comp_p1db, comp_u, noise_dphi_p, noise_pct, noise_u, np, op_flux, plt, sigma_phi, style):
    from scipy.optimize import minimize_scalar as _ms

    _uopt = _ms(lambda u: -np.abs(M.df0_du(u)) / np.abs(M.kerr(u)), bounds=(0.01, 0.49), method="bounded").x
    fig_d, _axs = plt.subplots(3, 1, figsize=(style.COLUMN, 5.0), sharex=True, layout="constrained")
    _axs[0].semilogy(noise_u, noise_dphi_p, color=style.BLUE)
    _axs[0].set_ylabel(r"pump flux $\delta\Phi_p$ ($\Phi_0$)")
    _axs[1].plot(noise_u, noise_pct[4] - noise_pct[0], color=style.BLUE)
    _axs[1].set_ylabel("5–95 % gain spread (dB)\n" + rf"$\sigma_\Phi$ = {sigma_phi:.0e} $\Phi_0$")
    _axs[1].set_ylim(0, None)
    _axs[2].plot(comp_u, comp_p1db, color=style.BLUE)
    _axs[2].set_ylabel(r"input $P_\mathrm{1dB}$ (dBm)")
    _axs[2].set_xlabel(r"bias $\Phi_\mathrm{dc}$ ($\Phi_0$)")
    # same validity limit as Fig. B: the small-swing pump model fails where the pump flux exceeds 0.1 Phi0
    _big = noise_dphi_p > 0.1
    for _ax in _axs:
        if _big.any():
            _ax.axvspan(noise_u[0], noise_u[_big][-1], color="0.85", zorder=0, lw=0)
        _ax.axvline(_uopt, color=style.GREEN, lw=.8)
        for _I, _u in op_flux.items():
            _ax.axvline(_u, color=style.GREY, lw=.6, ls="--")
    _axs[0].text(_uopt + 0.005, 0.5, "max |f₀′|/|K|", color=style.GREEN, fontsize=6.5, va="center",
                 transform=_axs[0].get_xaxis_transform())
    for _I, _u in op_flux.items():
        _axs[2].text(_u, np.nanmax(comp_p1db), f"{_I:.0f} µA", fontsize=6, rotation=90, va="top", ha="right",
                     color=style.GREY)
    if _big.any():
        _axs[0].text(0.03, 0.06, "pump flux > 0.1 Φ₀:\nmodel not valid", transform=_axs[0].transAxes,
                     fontsize=6, va="bottom")
    for _ax, _l in zip(_axs, "abc"):
        style.tag(_ax, _l)
    fig_d.savefig(FIG_DIR / "figD_bias_window.pdf")
    fig_d.savefig(FIG_DIR / "figD_bias_window.png")
    fig_d
    return (fig_d,)


@app.cell
def _(M, comp_p1db, comp_u, mo, np, op_flux):
    _u125 = op_flux[125.0]
    _pump_ratio = M.threshold_pump_flux(0.25) / M.threshold_pump_flux(_u125)
    _dp1 = float(np.interp(0.25, comp_u, comp_p1db) - np.interp(_u125, comp_u, comp_p1db))
    _uopt = 0.25
    try:
        from scipy.optimize import minimize_scalar as _ms
        _uopt = _ms(lambda u: -np.abs(M.df0_du(u)) / np.abs(M.kerr(u)), bounds=(0.01, 0.49),
                    method="bounded").x
    except Exception:
        pass
    mo.md(
        rf"""
        **Summary.** Low pump power (panel a) and robustness against flux noise and saturation
        (panels b, c) pull in opposite directions. The symbolic figure of merit
        $|f_0'|/|K|\propto\sin 2x$ (notebook 01) peaks at {_uopt:.3f} Φ₀, i.e. at the 80 µA bias that
        the report identifies as closest to quarter flux. The two gain measurements (125 and 130 µA,
        {op_flux[125.0]:.2f}–{op_flux[130.0]:.2f} Φ₀) lie on the steep flank: they need
        {_pump_ratio:.1f}× less pump flux ({20 * np.log10(_pump_ratio):.0f} dB less pump power) than Φ₀/4,
        at the price of a {_dp1:.0f} dB lower compression power and a larger sensitivity to flux noise.
        """
    )
    return


if __name__ == "__main__":
    app.run()
