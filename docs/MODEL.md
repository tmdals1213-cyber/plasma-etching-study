# Model and interpretation

## Argon discharge

The electrostatic approximation solves ∇²φ = −ρ/ε₀, E = −∇φ, and dx/dt = v, m dv/dt = qE. Electrons and Ar ions deposit charge with cloud-in-cell weights. Finite-difference Poisson operators have Dirichlet electrode boundaries and periodic transverse boundaries, solved with sine/Fourier transforms. The particle kernels advance half-step velocities and sample collisions against fixed neutral Ar at 10 Pa and 350 K. The gap is 25 mm, transverse widths are 4 mm, and the RF drive is 13.56 MHz with 250 V amplitude.

Collision cross-section fits/kinematics follow eduPIC. Excitation and ionization thresholds are 11.5 and 15.8 eV. Excitation is an effective electron-impact event-rate field, not an optical emission model. No magnetic field, reactive molecular chemistry or gas flow is solved.

The 3D bias study starts from a lifted 2D checkpoint and a two-RF uniform 3D transient. A smooth disc potential at the collector ramps to −80 V over half an RF cycle. This is an ideal segmented externally imposed potential, not a single equipotential Si wafer. The 6-RF study compares control, local bias, finer lateral mesh, doubled particle count and halved time step. Lateral grid sizes can exceed a representative bulk Debye length; sensitivity results must not be presented as complete convergence.

## Bosch feature model

A full 3D circular opening of radius 1 µm lies in a 3.5 × 3.5 µm reflective lateral cell. Separate Si, mask and polymer level sets evolve by ∂ψ/∂t + Vn|∇ψ| = 0. Monte Carlo ray tracing on the changing geometry yields normalized ion and neutral fluxes Γi and Γn. The prescribed ion source uses a cos^1000(θ) angular law and neutrals a cosine law; the library handles geometry occlusion, sticking and reflection. This is statistical ballistic transport, not E-field integration within the feature.

The effective normal velocity is ai Γi + an Γn, with coefficients in µm/s:

| Phase/material | ai | an |
|---|---:|---:|
| Passivation, all materials | +0.0003125 | +0.0100000 |
| Etch, Si | −0.0118125 | −0.0900000 |
| Etch, mask | −0.000590625 | −0.0045000 |
| Etch, polymer | −0.00546875 | −0.0030000 |

Neutral sticking is 0.1 during passivation; during etch it is 0.2 on Si/mask and 0.1 on polymer. Effective coefficients come from the ViennaPS Bosch example reproducing Ertl/Selberherr, DOI 10.1016/j.mee.2009.05.011. These nominal model seconds are not an equipment-calibrated recipe. Protective polymer deposition is an intentional part of the alternating Bosch sequence.

Reference: 25 nm grid, 128 rays per point, adaptive CFL 0.2, CPU_TRIANGLE engine, first-order spatial/forward-Euler advection. One-factor tests use 12.5 nm, 512 rays, CFL 0.1, and an independent seed. The deep cases use 30 cycles and a 2 µm initial mask. A wider opening reaching reflective boundaries is not an isolated-hole prediction.

## Saved flux and displayed trajectories

The fresh native replay retains 21 `.vpsd` states. Each frozen state is independently loaded and evaluated with zero surface velocity and phase-specific sticking; original checkpoint hashes are checked afterward. The flux seed is 20261203 and the ray count is 128. Native snapshots avoid spurious material interfaces introduced by reconstruction from display surfaces.

Incident-path plots draw independent source samples and compute first intersection with the actual 3D external surface, including reflective lateral boundaries. They stop at first impact and omit subsequent surface reflection/weight loss. Their animation speed is illustrative. This diagnostic does not feed back into the evolving geometry.

## Contour correction

Earlier display rasterization merged nearby scanline crossings and filled artificial vertical strips. The current method deduplicates exact segment geometry, nodes the line graph, polygonizes bounded faces and classifies each face with an even-odd rule. Only face interiors are rasterized. The check covered 114 geometry states × three materials, preserved the substrate, found no fill outside finite material bounds, and confirmed unchanged source geometry hashes and flux arrays. This was a display correction, not a changed physical result.
