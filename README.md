# Plasma and silicon etching study

Electrostatic **argon PIC–MCC** studies and a separate **3D Bosch silicon feature-evolution** study. This repository contains the numerical source, selected computed results, and checks. Large particle checkpoints, raw meshes, movies, audio, and local dashboards are excluded.

**The Ar discharge is not the source model for the Bosch calculation.** Bosch uses prescribed incident species distributions and effective surface rates; it does not solve an SF6/C4F8 discharge or feature charging.

![Calculated Bosch sections](results/figures/bosch_deep_sections.png)

## Main results

| Study | Computed result | Interpretation |
|---|---|---|
| 1D Ar reference reproduction | Electron-density relative L1 error **1.51%**; grounded mean ion-energy error **0.05%** | Comparison with eduPIC numerical reference, not experimental validation |
| 3D Ar collector-bias transient | Central mean incident ion energy **32.7 → 78.6 eV**, central flux ratio **3.19** | Six RF cycles; statistics over the last three; ideal imposed local −80 V collector potential |
| Bosch reference | **4.448 µm** maximum Si depth after 10 cycles | 25 nm grid, 128 rays/point, 5 s passivation + 11 s etch per cycle |
| Bosch grid / rays / advection / seed variants | **4.288 / 4.481 / 4.510 / 4.498 µm** | One-factor sensitivity tests; not a proof of convergence |
| Deep Bosch, passivation 3 / 5 / 7 s | **38.335 / 38.745 / 35.356 µm** after 30 cycles | Same 330 nominal etch seconds and 2 µm mask; total process times differ |
| Native phase replay | **21** geometry states with independent phase-end flux; **4.463 µm** final depth | Fresh same-settings run, **0.337%** depth difference from historical reference; not bitwise replay |

The 7 s case is 8.75% shallower than the 5 s case. The 3 s case has substantial lateral widening and reaches the reflective cell boundaries. These are model trends, not optimized or calibrated manufacturing recipes.

## What is solved

| | Argon plasma | Bosch feature evolution |
|---|---|---|
| Unknowns | Electron/ion positions and velocities; charge density; electrostatic potential | Si, mask and polymer interfaces; geometry-dependent normalized species flux |
| Equations | Poisson equation and particle equations of motion with Monte Carlo collisions | Level-set advection with effective flux-dependent normal velocity |
| Numerics | CIC deposition/gather; finite-difference Poisson, FFT/DST solve; particle push; Ar MCC | 3D multi-material level sets; Monte Carlo ray tracing; first-order spatial/forward-Euler advection; adaptive CFL |
| Boundary model | Absorbing electrodes, periodic lateral directions; prescribed electrode potentials | Full circular hole; reflective lateral cell; prescribed ion and neutral sources |
| Excluded | Reactive gas chemistry, etching, feature charging | Electrons, self-consistent electric fields, reactor discharge, charging, calibrated gas chemistry |

![Calculated Ar excitation](results/figures/argon_2d_excitation.png)

Purple represents computed **electron–Ar excitation rate**, not optical radiance. The display uses a nonlinear scale and smoothing, indicated in its legend. The Bosch purple glow used in explanatory movies is conceptual and is not an Ar-to-Bosch coupling result. Displayed incident paths are newly sampled trajectories under the source assumptions, not saved electron trajectories or historical solver particle tracks.

![Phase-end normalized ion flux](results/figures/bosch_phase_flux.png)

The flux color scale is dimensionless and fixed across the 21 native replay states (0–2.130). Values above one are allowed for normalized local flux. Flux was recalculated on frozen geometry at each phase end with phase-specific sticking, not saved at every advection substep. Material colors are categorical.

## Repository

- `src/plasma_2d`, `src/plasma_3d`: Ar PIC–MCC solvers, native C++ kernels and numerical checks.
- `src/plasma_bosch`: Bosch runner, eight case configurations, native replay/flux diagnostics and incident-path sampling.
- `results`: compact quantitative reports, phase histories, selected section geometry and figures.
- `scripts`: reproducible result plots and the corrected section rasterizer.
- `third_party`: attributed eduPIC 1D source and ViennaPS Bosch example.
- [Model details](docs/MODEL.md), [reproduction instructions](docs/REPRODUCTION.md), [attribution](NOTICE.md).

## Quick start

Python 3.11 or newer; the historical solver runs and native build were on Windows. Install dependencies into an isolated environment.

```text
python -m pip install -r requirements.txt
python scripts/plot_results.py
python src/plasma_2d/check_numerics.py
```

For Bosch, install `requirements-bosch.txt`, then run a tiny **execution smoke test**, not a physical result:

```text
python src/plasma_bosch/runner.py --config src/plasma_bosch/configs/smoke.json
```

The full case uses `configs/reference_025.json`; the deep cases can take many hours. CPU affinity is selected from available cores, capped at 16, with reduced process priority. Default safeguards pause at 12 GB available RAM, 16 GB worker RSS, or 40 GB free disk. Outputs remain local and are git-ignored. A checkpointed run can use `--resume`; its Monte Carlo stream is not bitwise resumed.

Historical Ar particle checkpoints are **not included**. Operator checks and result plotting work without them; historical transient reproduction requires the warm-start chain described in the reproduction guide. The provided results do not establish discharge steady state, full spatial/particle/time convergence, or agreement with an etched experimental sample.

## License

GPL-3.0; preserve upstream notices in `third_party` and `UPSTREAM_LICENSE`. See [NOTICE.md](NOTICE.md). Selected figures in this repository contain this study's computed data; no external footage is distributed.
