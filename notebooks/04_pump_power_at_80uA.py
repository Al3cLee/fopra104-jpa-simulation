import marimo

__generated_with = "0.13.0"
app = marimo.App(width="medium", app_title="04 · What pump power does the 80 µA bias need?")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    from jpa import data as D
    from jpa import dynamics as Dy
    from jpa import model as M
    from jpa import style
    from jpa.paths import FIG_DIR

    style.apply()
    return D, Dy, FIG_DIR, M, mo, np, plt, style


@app.cell
def _(mo):
    mo.md(
        r"""
        # 04 · What pump power does the 80 µA (≈Φ₀/4) bias need?

        At 80 µA the pump was tried at two generator settings and no gain peak was visible. Here the
        model is used to predict the response at 80 µA for any generator power.

        **Calibration (generator power → pump flux at the SQUID).** The two gain measurements give
        the pump flux that was actually reached: at each bias the signal–idler fit (notebook 03)
        returns $g$, and $\delta\Phi_p = 2g/|f_0'|$. With a fixed pump line,
        $\delta\Phi_p\propto10^{P/20}$. The two measurements disagree by several dB (notebook 03,
        "pump-power bookkeeping"), so both are carried along as an uncertainty band:

        * **cal. A** — 125 µA, 0 dBm (the less efficient one, conservative),
        * **cal. B** — 130 µA, −10 dBm (the more efficient one, optimistic).

        **Model.** For large pump swings the first-order coupling is not enough: the flux swing at
        Φ₀/4 approaches ±0.1 Φ₀, across which the slope changes several-fold. The time-averaged
        resonance $\bar f_0$ and the first harmonic $f_1$ of $f_0(\Phi_\mathrm{dc}+\delta\Phi_p\cos\omega_pt)$
        are therefore computed exactly (Fourier transform), giving $g=f_1/2$ and the pump-induced
        shift to all orders. Selected points are checked with the full lab-frame oscillator
        (no RWA, Kerr included).
        """
    )
    return


@app.cell
def _(D, M, np):
    # --- calibration from the two measured gain traces (same procedure as notebook 03)
    calib = {}
    for (_I, _P), (_off, _on) in D.GAIN_PAIRS.items():
        _dip = D.fit_dip(_off, M.f0(M.flux_from_current(_I)) - 12e6)
        _fit = D.fit_pumped(_on, _dip)
        _u = float(M.flux_from_f0(_dip.f0)[0])
        _f0b, _f1, _ = M.pumped_resonance_harmonics(_u, np.geomspace(1e-4, 0.2, 400))
        # invert g = f1/2 (exact first harmonic) for the pump flux reached in the experiment
        _dphi = float(np.interp(_fit.g, _f1 / 2, np.geomspace(1e-4, 0.2, 400)))
        calib[_I] = dict(P_dBm=_P, dphi_ref=_dphi, u=_u, r=_fit.r)
    cal_A = calib[125.0]["dphi_ref"] * 10 ** (-calib[125.0]["P_dBm"] / 20)   # Phi0 at 0 dBm
    cal_B = calib[130.0]["dphi_ref"] * 10 ** (-calib[130.0]["P_dBm"] / 20)
    return cal_A, cal_B, calib


@app.cell
def _(cal_A, cal_B, calib, mo, np):
    mo.md(
        f"""
        | reference | bias | generator | fitted r | pump flux reached | ⇒ pump flux at 0 dBm |
        |---|---|---|---|---|---|
        | cal. A | 125 µA ({calib[125.0]['u']:.3f} Φ₀) | {calib[125.0]['P_dBm']:.0f} dBm | {calib[125.0]['r']:.2f} | {calib[125.0]['dphi_ref'] * 1e3:.1f} mΦ₀ | {cal_A * 1e3:.1f} mΦ₀ |
        | cal. B | 130 µA ({calib[130.0]['u']:.3f} Φ₀) | {calib[130.0]['P_dBm']:.0f} dBm | {calib[130.0]['r']:.2f} | {calib[130.0]['dphi_ref'] * 1e3:.1f} mΦ₀ | {cal_B * 1e3:.1f} mΦ₀ |

        The two calibrations differ by {20 * np.log10(cal_B / cal_A):.1f} dB in pump power.
        """
    )
    return


@app.cell
def _(M, cal_A, cal_B, np):
    dev = M.DEVICE
    u80 = float(M.flux_from_current(80.0))
    P_grid = np.arange(-15.0, 22.01, 0.25)                    # generator power (dBm)

    signal_offset = 0.08 * dev.kappa                          # same offset as the lab-frame checks

    def response(P, cal, retune):
        """Gain at f_p/2 + 0.08 kappa (centre of the gain curve) for generator power P at 80 uA."""
        dphi = cal * 10 ** (P / 20)
        f0b, f1, _ = M.pumped_resonance_harmonics(u80, dphi)
        g = f1 / 2
        f_half_pump = f0b if retune else np.full_like(f0b, M.f0(u80))   # retuned vs. fp = 2 f0(pump off)
        unstable = M.instability_rate(g, f0b - f_half_pump, dev.kappa) > 0
        gs, _ = M.reflection_pumped(f_half_pump + signal_offset, f0b, dev.kappa_ext, dev.kappa_int,
                                    f_half_pump, g)
        Gc = np.where(unstable, np.nan, np.abs(gs) ** 2)
        return dict(dphi=dphi, g=g, shift=f0b - M.f0(u80), Gc=Gc, unstable=unstable)

    curves = {(c, rt): response(P_grid, cal, rt)
              for c, cal in (("A", cal_A), ("B", cal_B)) for rt in (False, True)}
    return P_grid, curves, dev, response, signal_offset, u80


@app.cell
def _(M, P_grid, curves, dev, np, u80):
    def first_P(mask):
        return float(P_grid[np.argmax(mask)]) if mask.any() else np.nan

    G_pumpoff = float(curves[("A", True)]["Gc"][0])            # weakest pump ~ pump off
    milestones = {}
    for _key, _c in curves.items():
        _GdB = 10 * np.log10(_c["Gc"])
        milestones[_key] = dict(
            G0dB=first_P(_GdB > 0),                                  # peak rises above the baseline
            G10dB=first_P(_GdB > 10),
            threshold=first_P(_c["unstable"]),
        )
    dphi_c = float(M.threshold_pump_flux(u80))
    return G_pumpoff, dphi_c, first_P, milestones


@app.cell
def _(Dy, M, cal_A, cal_B, np, u80):
    # --- spot checks with the full lab-frame oscillator (pump at 2 f0 of the unpumped resonance and
    #     re-tuned), at the two generator settings that were tried (0, +10 dBm), at -10 dBm and at higher powers
    check_P = np.array([-10.0, 0.0, 10.0, 15.0, 18.0, 20.0])
    _rows_u, _rows_p, _rows_rt = [], [], []
    for _cal in (cal_A, cal_B):
        _rows_p.append(_cal * 10 ** (check_P / 20))
    check_dphi = np.concatenate(_rows_p)
    check_cal = np.repeat(["A", "B"], len(check_P))
    lab_fixed = Dy.lab_frame_gain(np.full(len(check_dphi), u80), check_dphi, detuning_in_kappa=0.08,
                                  settle_in_kappa=220.0, steps_per_period=32, window_in_beats=1.0,
                                  retune_pump=False)
    lab_retuned = Dy.lab_frame_gain(np.full(len(check_dphi), u80), check_dphi, detuning_in_kappa=0.08,
                                    settle_in_kappa=220.0, steps_per_period=32, window_in_beats=1.0,
                                    retune_pump=True)
    return check_P, check_cal, check_dphi, lab_fixed, lab_retuned


@app.cell
def _(FIG_DIR, G_pumpoff, M, P_grid, check_P, check_cal, curves, dev, dphi_c, lab_fixed, lab_retuned,
      milestones, np, plt, style, u80):
    fig_80, (_a, _b) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.9), layout="constrained",
                                    gridspec_kw=dict(width_ratios=[1.25, 1]))
    _sty = {("A", True): (style.BLUE, "-"), ("A", False): (style.BLUE, "--"),
            ("B", True): (style.ORANGE, "-"), ("B", False): (style.ORANGE, "--")}
    for _key, _c in curves.items():
        _col, _ls = _sty[_key]
        _lbl = f"cal. {_key[0]}, pump " + ("re-tuned" if _key[1] else "at 2f₀(off)")
        # beyond the first threshold crossing the device is a parametric oscillator: stop the curve
        _below = P_grid < milestones[_key]["threshold"] if np.isfinite(milestones[_key]["threshold"]) else np.ones_like(P_grid, bool)
        _a.plot(P_grid[_below], 10 * np.log10(_c["Gc"][_below]), _ls, color=_col, label=_lbl)
        if _c["unstable"].any():
            _a.axvline(P_grid[np.argmax(_c["unstable"])], color=_col, ls=":", lw=.7)
    for _lab, _m, _col in ((lab_retuned, "o", None), (lab_fixed, "s", None)):
        for _cal, _c in (("A", style.BLUE), ("B", style.ORANGE)):
            _sel = check_cal == _cal
            _Pp = np.tile(check_P, 2)
            _past = _Pp >= milestones[(_cal, True)]["threshold"]
            _ok = _sel & ~_lab["oscillating"] & ~_past
            _osc = _sel & (_lab["oscillating"] | _past)
            _a.plot(_Pp[_ok], 10 * np.log10(_lab["gain"][_ok]), _m, ms=3.3, mfc="white", mec=_c, mew=.8)
            _a.plot(_Pp[_osc], np.full(_osc.sum(), 23.0 if _cal == "A" else 24.3), "x", ms=4, color=_c)
    _a.axhline(10 * np.log10(G_pumpoff), color=style.GREY, lw=.6)
    _a.text(-14.5, 10 * np.log10(G_pumpoff) + 0.5, "pump off (dip)", fontsize=6.3, color=style.GREY)
    _a.axhline(10, color=style.GREY, lw=.6, ls="--")
    # generator settings actually used at 80 uA in the experiment (the -10 dBm point is simulated only)
    for _P in (0.0, 10.0):
        _a.axvspan(_P - 0.4, _P + 0.4, color="0.85", zorder=0)
        _a.text(_P, 6.5, "measured\nsetting", fontsize=5.5, ha="center", va="center", color=style.GREY)
    _a.set(xlabel="pump generator power (dBm)", ylabel=r"gain at $f_p/2+0.08\kappa$, 80 µA (dB)", ylim=(-4, 25),
           xlim=(-15, 22))
    _a.legend(fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    _a.text(0.99, 0.03, "lines: first-harmonic model\no/□: lab-frame (re-tuned / fixed pump)\n×: above threshold (self-oscillation)",
            transform=_a.transAxes, ha="right", va="bottom", fontsize=6)
    style.tag(_a, "a")

    # (b) expected VNA traces at 80 uA, cal. A, pump re-tuned, with the measurement's 13.3 MHz grid
    _f = np.arange(5.70e9, 5.90e9, 13.333e6)
    _fd = np.linspace(5.70e9, 5.90e9, 3000)
    for _P, _col in ((0.0, style.GREY), (10.0, style.GREEN), (16.0, style.BLUE), (19.0, style.RED)):
        _dphi = float(curves[("A", True)]["dphi"][np.argmin(np.abs(P_grid - _P))])
        _f0b, _f1, _ = M.pumped_resonance_harmonics(u80, _dphi)
        _g = float(_f1) / 2
        if M.instability_rate(_g, 0.0, dev.kappa) > 0:
            continue
        _gs, _ = M.reflection_pumped(_fd, float(_f0b), dev.kappa_ext, dev.kappa_int, float(_f0b), _g)
        _gsS, _ = M.reflection_pumped(_f, float(_f0b), dev.kappa_ext, dev.kappa_int, float(_f0b), _g)
        _b.plot(_fd / 1e9, 10 * np.log10(np.abs(_gs) ** 2), color=_col, lw=.9,
                label=rf"{_P:+.0f} dBm ($\delta\Phi_p$ = {_dphi * 1e3:.0f} m$\Phi_0$)")
        _b.plot(_f / 1e9, 10 * np.log10(np.abs(_gsS) ** 2), "o", ms=2.6, color=_col)
    _b.axhline(10, color=style.GREY, lw=.6, ls="--")
    _b.set(xlabel="signal frequency (GHz)", ylabel="gain vs baseline (dB)", xlim=(5.72, 5.88), ylim=(-4, 25))
    _b.legend(fontsize=6, loc="upper left", title="cal. A, pump re-tuned", title_fontsize=6)
    style.tag(_b, "b")
    fig_80.savefig(FIG_DIR / "fig04_pump_power_at_80uA.pdf")
    fig_80.savefig(FIG_DIR / "fig04_pump_power_at_80uA.png")
    fig_80
    return (fig_80,)


@app.cell
def _(G_pumpoff, P_grid, curves, dphi_c, lab_fixed, lab_retuned, check_P, check_cal, milestones, mo, np):
    def _row(key):
        m = milestones[key]
        return (f"| cal. {key[0]} | {'re-tuned' if key[1] else 'fixed at 2f₀(off)'} | "
                f"{m['G0dB']:+.1f} | {m['G10dB']:+.1f} | {m['threshold']:+.1f} | "
                f"{m['threshold'] - m['G10dB']:.1f} |")

    def _g(key, P):
        c = curves[key]
        i = np.argmin(np.abs(P_grid - P))
        return "self-oscillation" if c["unstable"][i] else f"{10 * np.log10(c['Gc'][i]):+.1f} dB"

    def _lab(cal, P):
        i = np.flatnonzero((check_cal == cal) & (np.tile(check_P, 2) == P))[0]
        return "self-osc." if lab_retuned["oscillating"][i] else f"{10 * np.log10(lab_retuned['gain'][i]):+.1f} dB"

    mo.md(
        f"""
        ### Result

        | calibration | pump frequency | gain > 0 dB from | 10 dB gain at | self-oscillation from | window 10 dB → threshold (dB) |
        |---|---|---|---|---|---|
        {_row(("A", True))}
        {_row(("A", False))}
        {_row(("B", True))}
        {_row(("B", False))}

        Generator power in dBm; gain referenced to the off-resonant baseline (pump off at this
        frequency: {10 * np.log10(G_pumpoff):+.1f} dB, the dip). First-order threshold pump flux at
        80 µA: {dphi_c * 1e3:.0f} mΦ₀.

        **At the simulated settings** (0 and +10 dBm were tried in the experiment, −10 dBm only simulated; pump re-tuned; lab-frame check in brackets):

        | generator | cal. A | cal. B |
        |---|---|---|
        | −10 dBm | {_g(("A", True), -10)} ({_lab("A", -10.0)}) | {_g(("B", True), -10)} ({_lab("B", -10.0)}) |
        | 0 dBm | {_g(("A", True), 0)} ({_lab("A", 0.0)}) | {_g(("B", True), 0)} ({_lab("B", 0.0)}) |
        | +10 dBm | {_g(("A", True), 10)} ({_lab("A", 10.0)}) | {_g(("B", True), 10)} ({_lab("B", 10.0)}) |

        * At **0 dBm** the pump barely changes the dip in either calibration: no gain peak is expected.
        * At **+10 dBm** the answer depends on the calibration: with cal. A a weak bump of ~2 dB
          above baseline appears (easily missed on a 13.3 MHz grid); with cal. B the 80 µA bias is
          already **above threshold** and self-oscillates at f_p/2, so the VNA would see the
          parametric oscillator rather than a clean gain peak — this may be the "nonlinear"
          behaviour you noticed.
        * **10 dB of gain needs ≈ {milestones[("A", True)]["G10dB"]:+.0f} dBm (cal. A) or
          ≈ {milestones[("B", True)]["G10dB"]:+.0f} dBm (cal. B)**, and self-oscillation follows only
          ~{milestones[("A", True)]["threshold"] - milestones[("A", True)]["G10dB"]:.0f} dB higher. A 10 dB step
          in pump power (0 → +10 dBm) is far coarser than this window, so it can jump straight from
          "no visible gain" to "oscillating". Steps of ≤ 0.5 dB, with the pump frequency re-tuned at each
          step, are needed near threshold.

        **Interpretation.** No gain peak at 80 µA is explained by the pump strength alone: too weak at
        0 dBm, and at +10 dBm either still too weak or already past threshold, depending on how
        efficiently the pump couples at this frequency. The full lab-frame model, which includes the
        non-sinusoidal modulation, the pump-induced shift and the Kerr term, amplifies normally inside
        the window, so intrinsic nonlinearity is not what prevents gain. Extrinsic high-power effects
        (heating, saturation by pump leakage) are not modelled.
        """
    )
    return


if __name__ == "__main__":
    app.run()
