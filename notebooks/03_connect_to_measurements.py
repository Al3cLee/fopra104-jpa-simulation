import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium", app_title="03 · Model vs. measurement")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.optimize import least_squares

    from jpa import data as D
    from jpa import model as M
    from jpa import style
    from jpa.paths import FIG_DIR

    style.apply()
    return D, FIG_DIR, M, least_squares, mo, np, pd, plt, style


@app.cell
def _(mo):
    mo.md(
        r"""
        # 03 · Connecting the model to the FoPra 104 measurements

        This notebook takes the physical pictures of the report's introduction and checks them
        against the measured data in `FoPra 104/` and the numbers in `results.tex`:

        1. **Tuning curve** — the fitted Eq. (1.19), its exact parent Eq. (1.16), and what the slope,
           curvature and Kerr coefficient are at the measured biases (80, 125, 130 µA).
        2. **Loss rates** — complex fits of the pump-off reflection dips give $\kappa_\mathrm{ext}$,
           $\kappa_\mathrm{int}$, i.e. the $Q_\mathrm{ext}, Q_\mathrm{int}$ that enter Eqs. (1.22)/(eq:Gs0).
        3. **Gain reference** — the introduction defines $G$ relative to the off-resonant baseline;
           the results section divides by the pump-off trace at the same frequency.
        4. **Gain model** — the signal–idler solution fitted to the pumped traces: pump strength
           $r=\epsilon/\epsilon_c$, pump detuning, implied pump flux, and the pump-power bookkeeping.
        5. **Noise** — the vacuum bound of Table I vs. the thermal bound of Eq. (eq:thermal) at 4.2 K.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""## 1 · Tuning curve: Eq. (1.19) vs. Eq. (1.16)""")
    return


@app.cell
def _(D, M, least_squares, np):
    flux_df = D.load_flux_curve()
    I_uA = flux_df["current_A"].to_numpy() * 1e6
    f_meas = flux_df["frequency_Hz"].to_numpy()
    _dev0 = M.DEVICE

    def _make_dev(p):
        return _dev0.with_(f_r=p[0] * 1e9, I_c=p[1] * 1e-6, period_uA=p[2], offset_uA=p[3])

    def _fit(model_fn):
        def resid(p):
            dv = _make_dev(p)
            return (model_fn(M.flux_from_current(I_uA, dv), dv) - f_meas) / 1e6
        p0 = [_dev0.f_r / 1e9, _dev0.I_c * 1e6, _dev0.period_uA, _dev0.offset_uA]
        r = least_squares(resid, p0, x_scale=[1e-3, 1e-2, 0.1, 0.1])
        return _make_dev(r.x), r.fun

    dev_119, res_119 = _fit(M.f0)
    dev_116, res_116 = _fit(M.f0_exact)
    return I_uA, dev_116, dev_119, f_meas, flux_df, res_116, res_119


@app.cell
def _(M, dev_116, dev_119, mo, np, res_116, res_119):
    _rms = lambda r: float(np.sqrt(np.mean(r**2)))
    mo.md(
        f"""
        | model | f_r (GHz) | I_c per junction (µA) | period (µA) | offset (µA) | rms residual (MHz) | max |res| (MHz) |
        |---|---|---|---|---|---|---|
        | Eq. (1.19) (report) | {dev_119.f_r / 1e9:.4f} | {dev_119.I_c * 1e6:.4f} | {dev_119.period_uA:.2f} | {dev_119.offset_uA:.2f} | {_rms(res_119):.2f} | {np.abs(res_119).max():.1f} |
        | Eq. (1.16), exact | {dev_116.f_r / 1e9:.4f} | {dev_116.I_c * 1e6:.4f} | {dev_116.period_uA:.2f} | {dev_116.offset_uA:.2f} | {_rms(res_116):.2f} | {np.abs(res_116).max():.1f} |

        The unweighted refit lands close to the values in `results.tex` (f_r = 5.9225 GHz,
        I_c = 0.5511 µA, ΔI = 331.33 µA, obtained there with a robust, outlier-masked fit; with those
        parameters `jpa.model` reproduces the report's fitted curve to < 1 Hz). Solving the exact transcendental Eq. (1.16) instead changes the parameters
        by less than their uncertainties and does **not** remove the large residuals near half flux
        (largest at the points beyond 0.55 Φ₀): the neglected Laurent terms shift f₀ by only
        ~{(M.f0_exact(0.44) - M.f0(0.44))[0] / 1e6:.1f} MHz at 0.44 Φ₀. Screening is negligible
        (β_L = {2 * M.DEVICE.L_loop * M.DEVICE.I_c / M.PHI0:.4f}), so those residuals more likely come from
        tracking a broadened, shallow dip near the trough, from junction asymmetry, or from flux drift
        during the sweep.
        """
    )
    return


@app.cell
def _(FIG_DIR, I_uA, M, dev_116, dev_119, f_meas, np, plt, res_116, res_119, style):
    from matplotlib.gridspec import GridSpec as _GS

    fig_flux = plt.figure(figsize=(style.DOUBLE, 4.6), layout="constrained")
    _gs = _GS(2, 2, figure=fig_flux, height_ratios=[1.6, 1])
    _a = fig_flux.add_subplot(_gs[0, 0])
    _b = fig_flux.add_subplot(_gs[1, 0], sharex=_a)
    _c = fig_flux.add_subplot(_gs[:, 1])
    _u_meas = M.flux_from_current(I_uA, dev_119)
    _ud = np.linspace(_u_meas.min(), _u_meas.max(), 2000)
    _ud = _ud[np.abs(M.wrap(_ud)) < 0.47]
    _a.plot(_u_meas, f_meas / 1e9, "o", ms=3, mfc="white", mec="0.15", mew=.6, label="measured")
    _f19 = M.f0(_ud, dev_119)
    _brk = np.r_[False, np.diff(_ud) > 0.01]
    _a.plot(np.where(_brk, np.nan, _ud), _f19 / 1e9, color=style.BLUE, label="Eq. (1.19) fit")
    _a.plot(np.where(_brk, np.nan, _ud), M.f0_exact(_ud, dev_116) / 1e9, "--", color=style.ORANGE,
            lw=.9, label="Eq. (1.16) fit")
    for _I, _lab in style.OPERATING_POINTS.items():
        _u = M.flux_from_current(_I, dev_119)
        _a.plot(_u, M.f0(_u, dev_119) / 1e9, "D", ms=4, color=style.RED if _I > 100 else style.GREEN)
        _a.annotate(f"{_I:.0f} µA", (_u, M.f0(_u, dev_119) / 1e9), xytext=(4, -9 if _I > 100 else 4),
                    textcoords="offset points", fontsize=6.5)
    _a.set(ylabel="resonance (GHz)")
    _a.legend(fontsize=6.5, loc="lower left")
    style.tag(_a, "a")
    _b.axhline(0, color="0.6", lw=.6)
    _b.plot(_u_meas, res_119, "o", ms=3, color=style.BLUE, label="Eq. (1.19)")
    _b.plot(_u_meas, res_116, "x", ms=3.5, color=style.ORANGE, label="Eq. (1.16)")
    _b.set(xlabel=r"external flux $\Phi_\mathrm{ext}$ ($\Phi_0$)", ylabel="residual (MHz)")
    _b.legend(fontsize=6.5, ncol=2, loc="lower center")
    style.tag(_b, "b")

    # (c) what the bias choice means physically
    _u = np.linspace(0.005, 0.47, 400)
    _c.semilogy(_u, np.abs(M.df0_du(_u)) / 1e9, color=style.BLUE, label=r"slope $|f_0'|$ (GHz/$\Phi_0$)")
    _c.semilogy(_u, np.abs(M.kerr(_u)) / 1e6, color=style.ORANGE, label=r"Kerr $|K|/2\pi$ (MHz)")
    _c.semilogy(_u, M.threshold_pump_flux(_u), color=style.GREEN, label=r"threshold pump flux (Φ₀)")
    _c.semilogy(_u, M.max_supercurrent(_u) * 1e6, color=style.GREY, label=r"$I_\mathrm{s,max}$ (µA)")
    _fom = np.abs(M.df0_du(_u)) / np.abs(M.kerr(_u))
    _c.semilogy(_u, _fom / _fom.max(), ":", color=style.PURPLE, label=r"$|f_0'|/|K|$ (norm.)")
    for _I in style.OPERATING_POINTS:
        _c.axvline(M.flux_from_current(_I), color=style.RED if _I > 100 else style.GREEN, lw=.6, ls="--")
    _c.set(xlabel=r"bias $\Phi_\mathrm{dc}$ ($\Phi_0$)", ylim=(1e-3, 30))
    _c.legend(fontsize=6.3, loc="lower left")
    style.tag(_c, "c")
    fig_flux.savefig(FIG_DIR / "fig03a_tuning_curve_and_bias.pdf")
    fig_flux.savefig(FIG_DIR / "fig03a_tuning_curve_and_bias.png")
    fig_flux
    return (fig_flux,)


@app.cell
def _(mo):
    mo.md(r"""## 2 · Loss rates from the pump-off reflection dips""")
    return


@app.cell
def _(D, M, np):
    dips = {}
    pumped = {}
    for (_I, _pw), (_off, _on) in D.GAIN_PAIRS.items():
        _guess = M.f0(M.flux_from_current(_I)) - 12e6
        dips[_I] = D.fit_dip(_off, _guess)
        pumped[_I] = D.fit_pumped(_on, dips[_I])
    dip_flux = {I: float(M.flux_from_f0(d.f0)[0]) for I, d in dips.items()}
    return dip_flux, dips, pumped


@app.cell
def _(D, FIG_DIR, dips, np, plt, style):
    fig_dips, _axs = plt.subplots(2, 2, figsize=(style.DOUBLE, 3.6), layout="constrained", sharex="col")
    for _j, (_I, _d) in enumerate(dips.items()):
        _off = D.GAIN_PAIRS[(_I, 0.0 if _I == 125 else -10.0)][0]
        _f, _dB, _ph = D.load_vna(_off)
        _sel = (_f >= _d.window[0]) & (_f <= _d.window[1])
        _fd = np.linspace(*_d.window, 1500)
        _m = _d.model(_fd)
        _axs[0, _j].plot(_f[_sel] / 1e9, _dB[_sel], "o", ms=2.6, mfc="white", mec="0.2", mew=.6)
        _axs[0, _j].plot(_fd / 1e9, 20 * np.log10(np.abs(_m)), color=style.BLUE)
        _axs[0, _j].plot(_fd / 1e9, _d.baseline_dB(_fd), "--", color=style.GREY, lw=.8)
        _bg = np.exp(1j * (_d.ph0 + 2 * np.pi * _d.tau * (_f[_sel] - D.F_REF)))
        _bgd = np.exp(1j * (_d.ph0 + 2 * np.pi * _d.tau * (_fd - D.F_REF)))
        _axs[1, _j].plot(_f[_sel] / 1e9, np.rad2deg(np.angle(np.exp(1j * _ph[_sel]) / _bg)), "o", ms=2.6,
                         mfc="white", mec="0.2", mew=.6)
        _axs[1, _j].plot(_fd / 1e9, np.rad2deg(np.angle(_m / (np.abs(_m) * _bgd))), color=style.BLUE)
        _axs[0, _j].set_title(
            f"{_I:.0f} µA, pump off: f₀ = {_d.f0 / 1e9:.4f} GHz\n"
            rf"$\kappa_\mathrm{{ext}}/2\pi$ = {_d.kappa_ext / 1e6:.1f} ± {_d.stderr['kappa_ext'] / 1e6:.1f} MHz, "
            rf"$\kappa_\mathrm{{int}}/2\pi$ = {_d.kappa_int / 1e6:.1f} ± {_d.stderr['kappa_int'] / 1e6:.1f} MHz",
            fontsize=6.5)
        _axs[1, _j].set_xlabel("frequency (GHz)")
    _axs[0, 0].set_ylabel(r"$|S_{21}|$ (dB)")
    _axs[1, 0].set_ylabel("phase − background (deg)")
    for _ax, _l in zip(_axs.ravel(), "abcd"):
        style.tag(_ax, _l)
    fig_dips.savefig(FIG_DIR / "fig03b_pump_off_dip_fits.pdf")
    fig_dips.savefig(FIG_DIR / "fig03b_pump_off_dip_fits.png")
    fig_dips
    return (fig_dips,)


@app.cell
def _(M, dip_flux, dips, mo):
    _rows = "\n".join(
        f"| {I:.0f} | {d.f0 / 1e9:.4f} ± {d.stderr['f0'] / 1e6:.1f} MHz | {M.f0(M.flux_from_current(I)) / 1e9:.4f} | "
        f"{dip_flux[I]:.3f} (coil: {M.flux_from_current(I):.3f}) | {d.kappa_ext / 1e6:.1f} ± {d.stderr['kappa_ext'] / 1e6:.1f} | "
        f"{d.kappa_int / 1e6:.1f} ± {d.stderr['kappa_int'] / 1e6:.1f} | {d.Q_ext:.0f} | {d.Q_int:.0f} | {d.Q_l:.0f} | "
        f"{d.eta:.2f} ({20 * __import__('math').log10(abs(d.eta)):.1f} dB) |"
        for I, d in dips.items()
    )
    mo.md(
        "| bias (µA) | f₀ (dip fit) | f₀ (flux fit) GHz | flux from f₀ (Φ₀) | κ_ext/2π (MHz) | κ_int/2π (MHz) | Q_ext | Q_int | Q_l | η = dip depth |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n" + _rows + "\n\n"
        "The resonator is strongly **over-coupled** (κ_ext ≫ κ_int): the dip is only a few dB deep but the "
        "phase winds by almost 360°, which is why the pump-off trace looks nearly flat in |S21|. "
        f"Q_ext ≈ {min(d.Q_ext for d in dips.values()):.0f}–{max(d.Q_ext for d in dips.values()):.0f} is lower "
        f"than the manual's example value 300; Q_int ≈ {min(d.Q_int for d in dips.values()):.0f}–"
        f"{max(d.Q_int for d in dips.values()):.0f} is close to its 1000. "
        "Both dips sit ≈12 MHz below the flux-curve fit at the same coil current, i.e. the bias was "
        "≈0.005 Φ₀ (≈1.7 µA) further along the flank during the gain measurements; we use the "
        "flux inferred from f₀ for the slope below."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 3 · Which reference defines the gain?

        The introduction (Sec. *Connecting the model to the measurement*) states that $G_s$ is defined
        relative to the incident power, so the reference is the **off-resonant baseline**, and that
        referencing to the dip "would overstate $G$ by the factor $\eta^{-2}$". The results section
        and Table I instead take pump-on minus pump-off **at the same frequency**, i.e. at the dip.
        Using the baseline from the dip fit:
        """
    )
    return


@app.cell
def _(D, M, dips, np):
    gain_rows = []
    gain_traces = {}
    _nth = None
    for (_I, _pw), (_off, _on) in D.GAIN_PAIRS.items():
        _d = dips[_I]
        _f, _on_dB, _ = D.load_vna(_on)
        _, _off_dB, _ = D.load_vna(_off)
        _sel = (_f >= _d.window[0]) & (_f <= _d.window[1])
        _f, _on_dB, _off_dB = _f[_sel], _on_dB[_sel], _off_dB[_sel]
        _base = _d.baseline_dB(_f)
        _k = int(np.argmax(_on_dB))
        _G_off = _on_dB[_k] - _off_dB[_k]
        _G_base = _on_dB[_k] - _base[_k]
        _nth = M.n_thermal(_f[_k], M.DEVICE.T)
        gain_rows.append(dict(
            bias_uA=_I, pump_dBm=_pw, f_GHz=_f[_k] / 1e9, on_dB=_on_dB[_k], off_dB=_off_dB[_k], base_dB=_base[_k],
            G_vs_off_dB=_G_off, G_vs_base_dB=_G_base,
            N_vac_off=float(M.added_noise_bound(10 ** (_G_off / 10))),
            N_vac_base=float(M.added_noise_bound(10 ** (_G_base / 10))),
            n_th=float(_nth), A_thermal_base=float(M.added_noise_bound(10 ** (_G_base / 10), _nth))))
        gain_traces[_I] = dict(f=_f, on=_on_dB, off=_off_dB, base=_base)
    return gain_rows, gain_traces


@app.cell
def _(gain_rows, mo):
    _r = "\n".join(
        f"| {g['bias_uA']:.0f} | {g['pump_dBm']:.0f} | {g['f_GHz']:.4f} | {g['on_dB']:.2f} | {g['off_dB']:.2f} | "
        f"{g['base_dB']:.2f} | **{g['G_vs_off_dB']:.2f}** | **{g['G_vs_base_dB']:.2f}** | {g['N_vac_off']:.3f} | "
        f"{g['N_vac_base']:.3f} | {g['A_thermal_base']:.1f} |" for g in gain_rows)
    mo.md(
        "| bias (µA) | pump (dBm) | M1 (GHz) | on (dB) | off (dB) | baseline (dB) | G vs pump-off (dB) | G vs baseline (dB) | N_min vac. (vs off) | N_min vac. (vs base) | A at 4.2 K (vs base) |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n" + _r + "\n\n"
        f"The pump-off level at M1 lies in the (shallow) dip, so the per-frequency difference overstates "
        f"the gain by the local dip depth, ≈{gain_rows[0]['base_dB'] - gain_rows[0]['off_dB']:.1f} dB and "
        f"{gain_rows[1]['base_dB'] - gain_rows[1]['off_dB']:.1f} dB. Referenced to the baseline, as the "
        f"introduction prescribes, the peak sampled gains are ≈{gain_rows[0]['G_vs_base_dB']:.1f} dB and "
        f"≈{gain_rows[1]['G_vs_base_dB']:.1f} dB — just **below** the 10 dB target (the baseline is a "
        f"linear fit over ±180 MHz; its uncertainty is a few tenths of a dB). Either the text in "
        f"`results.tex` or the definition in the introduction should be adjusted. With n_th = "
        f"{gain_rows[0]['n_th']:.1f} at 4.2 K, Eq. (eq:thermal) gives A ≈ {gain_rows[0]['A_thermal_base']:.0f} "
        f"added photons instead of ≈0.45 — the vacuum value in Table I is a bound for a millikelvin idler."
    )
    return


@app.cell
def _(FIG_DIR, M, gain_traces, np, plt, pumped, style):
    fig_ref, _axs = plt.subplots(2, 2, figsize=(style.DOUBLE, 3.8), layout="constrained", sharex="col",
                                 gridspec_kw=dict(height_ratios=[1.2, 1]))
    for _j, (_I, _t) in enumerate(gain_traces.items()):
        _a, _b = _axs[0, _j], _axs[1, _j]
        _a.plot(_t["f"] / 1e9, _t["off"], "--", color=style.ORANGE, lw=1, label="pump off")
        _a.plot(_t["f"] / 1e9, _t["on"], color=style.BLUE, lw=1, label="pump on")
        _a.plot(_t["f"] / 1e9, _t["base"], ":", color="k", lw=.8, label="off-resonant baseline (fit)")
        _a.set_title(f"{_I:.0f} µA", fontsize=7)
        _a.set_ylabel(r"$|S_{21}|$ (dB)")
        _a.legend(fontsize=6, loc="lower left")
        _b.axhline(0, color="0.7", lw=.5)
        _b.axhline(10, color=style.GREY, lw=.6, ls="--")
        _b.plot(_t["f"] / 1e9, _t["on"] - _t["off"], "s-", ms=2.5, color=style.ORANGE, lw=.7, mfc="white",
                label="on − off (results.tex)")
        _b.plot(_t["f"] / 1e9, _t["on"] - _t["base"], "o-", ms=2.5, color=style.BLUE, lw=.7, mfc="white",
                label="on − baseline (introduction)")
        _gf = pumped[_I]
        _fd = np.linspace(_t["f"].min(), _t["f"].max(), 3000)
        _b.plot(_fd / 1e9, _gf.gain_dB(_fd), color=style.BLUE, lw=.8, alpha=.6,
                label=rf"signal–idler fit, $r$ = {_gf.r:.2f}")
        _b.set(xlabel="frequency (GHz)", ylabel="gain (dB)", ylim=(-8, 22), xlim=(5.5, 5.8))
        _b.legend(fontsize=5.8, loc="upper right")
    for _ax, _l in zip(_axs.ravel(), "abcd"):
        style.tag(_ax, _l)
    _axs[0, 0].set_xlim(5.5, 5.8)
    _axs[0, 1].set_xlim(5.5, 5.8)
    fig_ref.savefig(FIG_DIR / "fig03c_gain_reference_and_fit.pdf")
    fig_ref.savefig(FIG_DIR / "fig03c_gain_reference_and_fit.png")
    fig_ref
    return (fig_ref,)


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 4 · What the gain fit says about the pump

        The pumped traces are fitted with the exact signal–idler solution (notebook 01, §6), holding
        $f_0,\kappa_\mathrm{ext},\kappa_\mathrm{int}$ at the pump-off values and leaving $f_p/2$ and $g$
        free. With 13.3 MHz frequency steps only 2–3 samples lie on the gain peak, so the fit pins down
        $r$ and the pump detuning only roughly; the peak between samples is not measured.
        """
    )
    return


@app.cell
def _(D, M, dip_flux, dips, mo, np, pumped):
    _rows, pump_flux = [], {}
    for (_I, _pw) in D.GAIN_PAIRS:
        _d, _gf = dips[_I], pumped[_I]
        _u = dip_flux[_I]
        _slope = abs(float(M.df0_du(_u)))
        _dphi = 2 * _gf.g / _slope
        pump_flux[_I] = (_dphi, _pw)
        _shift = float(M.pump_induced_shift(_u, _dphi))
        _G0 = M.center_gain(_gf.r, _d.kappa_ext, _d.kappa_int)
        _rows.append(
            f"| {_I:.0f} | {_pw:.0f} | {_u:.3f} | {_slope / 1e9:.2f} | {_gf.r:.2f} | {10 * np.log10(_G0):.1f} | "
            f"{(_gf.f_half_pump - _d.f0) / 1e6:+.1f} | {_shift / 1e6:+.1f} | {_dphi * 1e3:.1f} |")
    (_d125, _p125), (_d130, _p130) = pump_flux[125.0], pump_flux[130.0]
    pump_power_pred_dB = 20 * np.log10(_d130 / _d125)
    pump_power_meas_dB = _p130 - _p125
    # slope only (same r at both biases): the robust part of the prediction
    pump_power_slope_dB = 20 * np.log10(abs(M.df0_du(dip_flux[125.0]) / M.df0_du(dip_flux[130.0])))
    _at_bound = [I for I in pumped if pumped[I].r > 0.99]
    mo.md(
        "| bias (µA) | pump (dBm) | flux from f₀ (Φ₀) | |f₀′| (GHz/Φ₀) | fitted r = ε/ε_c | model centre gain (dB) | f_p/2 − f₀ (MHz) | pump-induced shift ¼f₀″δΦ² (MHz) | pump flux δΦ_p (mΦ₀) |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(_rows) + "\n\n"
        + (f"*The fitted r at {', '.join(f'{I:.0f}' for I in _at_bound)} µA sits at the bound r → 1: with "
           f"two samples on the peak the data only say the pump was close to threshold.*\n\n" if _at_bound else "")
        + f"**Pump-power bookkeeping.** At fixed pump frequency and line attenuation the pump power scales "
        f"as δΦ_p². For equal pump strength r, the steeper slope at 130 µA requires "
        f"**{pump_power_slope_dB:+.1f} dB** of pump power relative to 125 µA ({pump_power_pred_dB:+.1f} dB "
        f"with the fitted r values), whereas the generator setting changed by "
        f"**{pump_power_meas_dB:+.0f} dB**. The slope alone cannot account for a 10 dB difference. The remainder points to a less efficient pump at "
        f"125 µA, e.g. a pump frequency detuned from 2f₀ (not recorded), a frequency-dependent pump-line "
        f"transmission, or operation near saturation — the effects the results section lists as "
        f"unresolved. The model also expects the pump-induced shift to be only a few MHz, well below κ."
    )
    return pump_flux, pump_power_meas_dB, pump_power_pred_dB, pump_power_slope_dB


@app.cell
def _(mo):
    mo.md(
        r"""
        ## 5 · The introduction's gain picture with the measured loss rates

        Fig. 3(b) of the report draws Eq. (1.22) for the manual's example ($Q_\mathrm{ext}=300$,
        $Q_\mathrm{int}=1000$). Here the same curves use the fitted loss rates of the 125 µA dip, with
        the measured (baseline-referenced) gain samples placed at their offset from the fitted $f_p/2$.
        """
    )
    return


@app.cell
def _(FIG_DIR, M, dips, gain_traces, np, plt, pumped, style):
    fig_intro, (_a, _b) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.7), layout="constrained")
    _d = dips[125.0]
    _dw = np.linspace(-60e6, 60e6, 2001)
    for _r, _c in zip((0.0, 0.5, 0.8, 0.9, 0.95), (style.GREY, style.GREEN, style.BLUE, style.ORANGE, style.RED)):
        _gs, _ = M.reflection_pumped(_d.f0 + _dw, _d.f0, _d.kappa_ext, _d.kappa_int, _d.f0, _r * _d.kappa / 2)
        _a.plot(_dw / 1e6, 10 * np.log10(np.abs(_gs) ** 2), color=_c, ls="--" if _r == 0 else "-",
                label=f"r = {_r}")
    for _I, _m in ((125.0, "o"), (130.0, "s")):
        _t, _gf = gain_traces[_I], pumped[_I]
        _a.plot((_t["f"] - _gf.f_half_pump) / 1e6, _t["on"] - _t["base"], _m, ms=3.2, mfc="white",
                mec="k", mew=.7, label=f"measured {_I:.0f} µA")
    _a.axhline(10, color=style.GREY, lw=.6, ls=":")
    _a.set(xlabel=r"signal offset from $f_p/2$ (MHz)", ylabel="signal gain (dB)", ylim=(-8, 25))
    _a.legend(fontsize=6, ncol=2, loc="upper right")
    _a.set_title(rf"$Q_\mathrm{{ext}}$ = {_d.Q_ext:.0f}, $Q_\mathrm{{int}}$ = {_d.Q_int:.0f} (fitted, 125 µA)", fontsize=7)
    style.tag(_a, "a")
    # (b) gain-bandwidth trade-off
    _rr = np.linspace(0.05, 0.995, 400)
    _G0 = M.center_gain(_rr, _d.kappa_ext, _d.kappa_int)
    _bw = []
    for _r in _rr:
        _gs, _ = M.reflection_pumped(_d.f0 + _dw, _d.f0, _d.kappa_ext, _d.kappa_int, _d.f0, _r * _d.kappa / 2)
        _G = np.abs(_gs) ** 2
        _half = _G >= _G.max() / 2
        _bw.append((_dw[_half].max() - _dw[_half].min()) if _G.max() > 2 else np.nan)
    _bw = np.array(_bw)
    _b.loglog(10 ** (10 * np.log10(_G0) / 10), _bw / 1e6, color=style.BLUE, label="Eq. (1.22), 3 dB bandwidth")
    _b.loglog(_G0, _d.kappa / np.sqrt(_G0) / 1e6, "--", color=style.GREY, label=r"$\kappa/\sqrt{G}$")
    _b.axvline(10, color=style.GREY, lw=.6, ls=":")
    _b.axhline(13.33, color=style.ORANGE, lw=.8, ls="-.", label="VNA step 13.3 MHz")
    _b.set(xlabel="centre gain G (linear)", ylabel="gain bandwidth (MHz)", xlim=(2, 1e3))
    _b.legend(fontsize=6.3, loc="upper right")
    style.tag(_b, "b")
    fig_intro.savefig(FIG_DIR / "fig03d_gain_curves_measured_Q.pdf")
    fig_intro.savefig(FIG_DIR / "fig03d_gain_curves_measured_Q.png")
    fig_intro
    return (fig_intro,)


@app.cell
def _(dips, mo, np):
    _d = dips[125.0]
    _G10 = 10.0
    mo.md(
        f"""
        At 10 dB the expected 3 dB gain bandwidth is ≈κ/√G = {_d.kappa / np.sqrt(_G10) / 1e6:.0f} MHz,
        comparable to the 13.3 MHz VNA step: each gain peak is sampled by one or two points, so the
        measured maxima are lower bounds of the true peak gain and their positions are uncertain by
        ±7 MHz — consistent with the caveat in `results.tex`. A finer sweep (≤2 MHz) around f_p/2
        would resolve the peak and allow a real fit of r and the pump detuning.
        """
    )
    return


@app.cell
def _(M, dip_flux, dips, gain_rows, mo, np, pump_power_meas_dB, pump_power_slope_dB):
    from scipy.optimize import minimize_scalar as _ms

    _uopt = float(_ms(lambda u: -np.abs(M.df0_du(u)) / np.abs(M.kerr(u)), bounds=(0.01, 0.49),
                      method="bounded").x)
    _pump_ratio_dB = 20 * np.log10(M.threshold_pump_flux(_uopt) / M.threshold_pump_flux(dip_flux[125.0]))
    _K_ratio_dB = 10 * np.log10(M.kerr(dip_flux[125.0]) / M.kerr(_uopt))
    mo.md(
        f"""
        ## Summary: what the model adds to `results.tex`

        * **Bias position.** The gain biases correspond to {dip_flux[125.0]:.3f} and {dip_flux[130.0]:.3f} Φ₀
          (from the dip frequencies), on the steep flank; the optimum of slope/Kerr is at
          {_uopt:.3f} Φ₀ ({M.current_from_flux(_uopt):.0f} µA), i.e. the 80 µA point. Relative to it,
          the 125 µA bias needs {_pump_ratio_dB:.0f} dB less pump power but has a {_K_ratio_dB:.0f} dB
          larger Kerr coefficient, hence a correspondingly lower compression power, and a larger
          flux-noise sensitivity (notebook 02).
        * **Loss rates.** κ_ext/2π ≈ {dips[125.0].kappa_ext / 1e6:.0f} MHz, κ_int/2π ≈ {dips[125.0].kappa_int / 1e6:.0f}–{dips[130.0].kappa_int / 1e6:.0f} MHz
          (Q_ext ≈ {dips[125.0].Q_ext:.0f}, Q_int ≈ {dips[130.0].Q_int:.0f}–{dips[125.0].Q_int:.0f}): strongly over-coupled.
        * **Gain reference.** Baseline-referenced peak gains are {gain_rows[0]['G_vs_base_dB']:.1f} and
          {gain_rows[1]['G_vs_base_dB']:.1f} dB, versus 11.59 and 11.28 dB quoted relative to the pump-off
          trace; the introduction's own definition gives the lower numbers.
        * **Pump power.** The slope predicts {pump_power_slope_dB:+.1f} dB between the two biases at equal
          pump strength; the generator changed by {pump_power_meas_dB:+.0f} dB → the 125 µA pump was
          inefficient (detuned pump frequency or line transmission; not recorded).
        * **Noise.** At 4.2 K the idler is thermal (n_th ≈ {gain_rows[0]['n_th']:.0f}); the added noise bound is
          ≈{gain_rows[0]['A_thermal_base']:.0f} photons, not 0.46.
        """
    )
    return


if __name__ == "__main__":
    app.run()
