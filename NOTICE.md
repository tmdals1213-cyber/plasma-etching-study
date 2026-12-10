# Attribution and licensing

This source release is distributed under GNU GPL version 3. Retain the full license and upstream notices when redistributing modifications.

- **eduPIC**: Z. Donkó and collaborators, *eduPIC: an introductory particle based code for radio-frequency plasma simulation*, Plasma Sources Science and Technology 30, 095017 (2021), DOI [10.1088/1361-6595/ac0b55](https://doi.org/10.1088/1361-6595/ac0b55). Source: [donkozoltan/eduPIC](https://github.com/donkozoltan/eduPIC), commit `32050728c961a317d6d6acd6bc86d026da403326`. Included 1D C source retains its original notices. The 2D/3D solvers adapt Ar collision fits and kinematics and add CIC/Poisson/particle kernels and diagnostics.
- **ViennaPS** v4.7.0, **ViennaLS** v5.10.0: [ViennaTools/ViennaPS](https://github.com/ViennaTools/ViennaPS). Bosch runner adapted from `examples/boschProcess/boschProcessRayTracing.py`. Original example, configuration, license and source hashes are retained in `third_party/viennaps_bosch`. Scientific model reference: Ertl and Selberherr, DOI [10.1016/j.mee.2009.05.011](https://doi.org/10.1016/j.mee.2009.05.011).
- Python/NumPy/SciPy, VTK, Shapely, matplotlib and psutil are external dependencies under their respective licenses; their binaries are not distributed here.

Publication changes: portable resource selection, explicit input path for the 1D checkpoint, optional wall budget, documentation, compact results and plot regeneration. The numerical coefficients are unchanged. `docs/source_provenance.json` records original local-source hashes. This is an independent educational/numerical study, not an official eduPIC or ViennaPS release.

No third-party plasma footage, narration, proprietary process recipe or credentials are included.
