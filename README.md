# FoPra 104 — classical simulations of the flux-driven JPA

Three [marimo](https://marimo.io) notebooks (plain Python files) managed by `uv`, plus a small
package `jpa/` that they share. Everything uses the device parameters fitted in the report
(`f_r`, `I_c`, coil period/offset, `L_r = 20 nH`, `L_loop = 10 pH`) and the loss rates obtained
from the measured pump-off dips.

```bash
cd simulation
uv sync                                                # creates .venv and uv.lock
uv run marimo edit notebooks/01_symbolic_model.py      # interactive
uv run marimo run  notebooks/02_sweet_spot_simulation.py   # app view
uv run python notebooks/03_connect_to_measurements.py  # headless; writes figures/
```

| notebook | what it does | figures written to `figures/` |
|---|---|---|
| `01_symbolic_model.py` | **symbolica** derivations: slope/curvature of Eq. (1.19), loop screening, why Φ = 0 gives no first-order pumping, Kerr coefficient from the SQUID cosine, slope/Kerr ∝ sin 2x (optimum ≈ Φ₀/4), threshold pump flux and pump-induced shift, signal–idler solution = manual Eqs. (1.22)/(1.23), Eq. (1.16) → (1.19). Each result is checked numerically against `jpa/model.py`. | – |
| `02_sweet_spot_simulation.py` | **A**: lab-frame parametric Duffing oscillator (full f₀(Φ(t)), no RWA) — no gain at Φ = 0, gain ordered by slope, self-oscillation above threshold. **B**: gain statistics under slow flux noise (interactive σ_Φ, target gain). **C**: Kerr-limited 1 dB compression vs bias. **D**: bias window. | `figA_…`, `figB_…`, `figC_…`, `figD_…` |
| `04_pump_power_at_80uA.py` | Pump-power → pump-flux calibration from the two gain measurements; predicted gain at the 80 µA (≈Φ₀/4) bias vs generator power with exact large-swing pump harmonics, checked with the lab-frame oscillator. | `fig04_pump_power_at_80uA` |
| `03_connect_to_measurements.py` | Refit of the tuning curve (Eq. 1.19 and exact Eq. 1.16), complex fits of the pump-off dips (κ_ext, κ_int), gain referenced to baseline vs. pump-off trace, signal–idler fit of the pumped traces, pump-power bookkeeping, thermal noise bound, the introduction's gain picture with measured Q's. | `fig03a_…` … `fig03d_…` |

## `jpa/` package

* `model.py` – Eq. (1.19) with screening, derivatives, Kerr, pump coupling `g = ½|f₀′|δΦ_p`
  (= ε ω₀ of the manual), exact steady-state signal/idler reflection for arbitrary pump detuning,
  flux-noise gain, thermal photon number.
* `dynamics.py` – vectorised RK4 integrators for the lab-frame oscillator and the rotating-frame
  Kerr-parametric envelope, least-squares demodulation.
* `data.py` – VNA trace loader, dip fit, pumped-trace fit (paths relative to `../FoPra 104`).
* `sym.py` – thin helpers over the symbolica Python API (`replace` vs `replace_all` across
  versions, numeric evaluation, LaTeX).

## Notes

* Conventions: flux in units of Φ₀; all rates cyclic (κ means κ/2π). Gains are referenced to the
  off-resonant baseline, as defined in the report's introduction.
* The flux noise in notebook 02 is slow (quasi-static / Ornstein–Uhlenbeck, τ_c ≫ 1/κ), so RK4 /
  adiabatic steady states are appropriate. White noise would need an SDE integrator.
* The notebooks were developed without network access to PyPI: the numerical parts were executed
  headlessly, and every symbolica derivation was cross-checked with an independent computer-algebra
  run. If a symbolica method name differs in your installed version, adjust `jpa/sym.py`
  (the only place that touches the API).
