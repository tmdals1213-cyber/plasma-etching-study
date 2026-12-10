# Reproduction and verification

## Included versus omitted

The publication contains source, settings, compact histories, six selected section datasets and key figures. Full particles, random-state checkpoints, native domains, per-node flux arrays and video frames are not included. Selected figures preserve their original fixed legends. Rebuild quantitative depth plots and selected cross sections with `python scripts/plot_results.py`.

`results/validation` records checks from the completed studies. `publication_checks.json` records the checks rerun against the publication copies. Numerical reference agreement is not experimental validation.

## Bosch from scratch

```text
python -m pip install -r requirements-bosch.txt
python src/plasma_bosch/check_planar.py
python src/plasma_bosch/runner.py --config src/plasma_bosch/configs/reference_025.json
```

Replace the configuration with any of the other seven case files. Run cases sequentially when sharing a PC. The solver writes under `src/plasma_bosch/runs/<case>`. Full case outputs can be large. `--resume` verifies configuration hashes and restores native geometry; restarting in mid-phase does not preserve a bitwise-identical MC stream. To request a checkpointed stop, create `src/plasma_bosch/STOP_REQUESTED`; remove it before resuming.

Optional `wall_time_limit_enabled: true` plus `wall_hours` enables a wall budget. Otherwise no wall limit applies. Default memory/disk safeguards are intentionally conservative; the tiny smoke configuration still requires these free-resource floors.

The historical reference underwent restarts. To regenerate the 21-state native diagnostic sequence independently:

```text
python src/plasma_bosch/replay_flux.py
python src/plasma_bosch/prepare_native_paths.py
python src/plasma_bosch/sample_incident_paths.py --run src/plasma_bosch/flux_evolution/native_replay --target src/plasma_bosch/flux_evolution/native_replay/incident_paths
```

Replay uses fixed reference settings and refuses to redo an existing completed sequence. It compares final depth with the recorded historical value. `prepare_native_paths.py` requires all 21 native checkpoints and exports external-only surfaces. The incident-path tool is specifically bounded to this 3.5 µm-wide reference cell and approximately 5 µm depth; do not apply it unchanged to the deep cases.

## Argon numerical checks and Windows native build

```text
python -m pip install -r requirements.txt
python src/plasma_2d/check_numerics.py
```

The native kernels use Windows `__declspec(dllexport)` and load `native_particles.dll`. Compile each C++ file separately in an MSVC x64 Developer Command Prompt, with C++17 enabled, or a compatible Windows clang++/MinGW toolchain. For MSVC, from each of `src/plasma_2d` and `src/plasma_3d`:

```text
cl /O2 /std:c++17 /EHsc /LD native_particles.cpp /Fe:native_particles.dll
```

Then:

```text
python src/plasma_2d/check_native.py
python src/plasma_2d/check_checkpoint.py
python src/plasma_3d/check_numerics.py
```

These exercise deposition/gather, manufactured Poisson solutions, dimensional reduction, particle pushing, collision/population accounting and checkpoint RNG continuity. Porting the native library to another OS requires export and shared-library filename changes. Python-only 2D operator checks do not require the native library.

## Historical Ar warm-start chain

1. The included upstream `third_party/edupic/eduPIC.cc` generates the 1D Ar discharge; follow its source/header settings and upstream instructions. The reported 1D comparison used cycle 3021 with the last 1000 cycles averaged, against author-supplied reference data. The reference dataset and original 1D binary checkpoint are not bundled.
2. Set `EDUPIC_CHECKPOINT` to a compatible `picdata.bin` (or place it at `inputs/edupic/picdata.bin`). Place `accepted_checkpoint.json` beside it, containing its actual `sha256` and `cycles: 3021`; the solver checks the digest and required cycle count before loading. The original accepted metadata is in `results/validation/edupic_checkpoint.json`. A newly generated run needs its own verified metadata. Run `src/plasma_2d/pic2d.py`; its default 2000 steps produce the 0.25-RF initial 2D handoff. The checkpoint reader implements the supplied eduPIC C binary layout, not an arbitrary checkpoint format.
3. Build the 2D DLL and run `src/plasma_2d/continue_sampling.py` to the default RF16 checkpoint. It starts a documented new MC stream at the initial Python-to-native handoff.
4. Build the 3D DLL. `python src/plasma_3d/run.py --case uniform --steps 16000` lifts the 2D checkpoint and evolves two RF cycles. `patterned` is a separate prescribed boundary-potential example.
5. `python src/plasma_3d/bias_study.py --help` lists the five bias-study cases. Each starts from `src/plasma_3d/uniform/particles.npz`; the default is six RF cycles. `analyze_bias.py` requires the completed case outputs.

Regenerated statistical outputs can differ with compiler/library versions and random streams. The excluded historical warm starts mean this small repository does not promise bitwise historical reproduction or a one-command reproduction of all figures.
