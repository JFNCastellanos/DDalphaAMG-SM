# Coarse gauge links: SVD / low-rank analysis — working notes

State of the work on exporting the coarse gauge links of DDalphaAMG-SM (2D Schwinger model) and analysing them with SVD.
Written so the work can be picked up later (by a person or by Claude) on another machine. Last updated 2026-12-10.

## 1. Goal

Understand how well the coarse links G1 = A(x), G2 = B_μ(x), G3 = C_μ(x) of the AMG coarse operator can be approximated by a
rank-k truncated SVD. They are 2Nv x 2Nv matrices per coarse block (and direction). This could be used to compress or cheapen the coarse operator.

## 2. Conventions (read before touching the data)

Coarse operator, as implemented in `Level::D_operator` (`src/level.cpp`):

    D_c v(x) = (m0 + 2 - i tm γ5) v(x) - A(x) v(x) - Σ_μ [ B_μ(x) v(x+μ) + C_μ(x) v(x-μ) ]

- **Mass term:** (m0+2) is **not** included in G1.
- **Antiperiodic sign:** the -1 for hops across the time boundary is applied inside `D_operator` (`rsign_l`, `lsign_l`).
  It is **not** stored in B and C. It does not affect singular values.
- **Directions:** μ = 0 is the **t** direction and μ = 1 is the **x** direction (`rpb_l`/`lpb_l`).
- **In-memory layout:** `G1[n][alf][bet][a][b]`, `G2/G3[n][alf][bet][a][b][mu]`, with n = x*(Nt+2)+t including halos.
  The row is (alf, a) and the column is (bet, b).
- **Spinor order:** spinor dofs are ordered `c*2 + alf` (color-major). The exported matrices use row `alf*Nv + a` instead.

### Export file format (`AlgebraicMG::write_coarse_links`, documented in `include/amg.h`)

- **Header:** 4 x int32 = `NX, NT, Nv, ndir`. NX, NT are the global coarse sites (blocks); ndir is 1 for G1 and 2 for G2/G3.
- **Data:** complex128, C order `[x][t][mu][alf][a][bet][b]`, halos excluded.
- **numpy:** `np.fromfile(f, np.complex128, offset=16).reshape(NX, NT, ndir, 2*Nv, 2*Nv)`. Each `[x, t, mu]` is the 2Nv x 2Nv matrix.

## 3. Code changes in the C++

| Where | What |
|---|---|
| `src/amg.cpp`, `include/amg.h` | `AlgebraicMG::write_coarse_links(tag)` writes G1/G2/G3 of every level l ≥ 1 to `G{1,2,3}_level{l}_{tag}_{NX}x{NT}.bin` with MPI-IO |
| `src/variables.cpp`, `include/variables.h` | `AMGV::export_coarse_links` (default `true`): on/off switch for writing the links after every AMG solver call |
| `src/methods.cpp` | the solvers call `write_coarse_links` after timing. Tags: `Vcycle`, `Kcycle` (FGMRES+AMG), `standalone_Vcycle`/`standalone_Kcycle`, `StoreMatrices` |
| `src/methods.cpp`, `include/methods.h` | `Methods::ExportCoarseLinks()`: only the AMG set-up, then writes links with tag `setup` |
| `src/main.cpp` | `#ifdef EXPORT_LINKS_ONLY` block: calls only `ExportCoarseLinks()` and exits. Normal builds are unaffected |
| `run_ensemble_links.sh` | builds with `-DEXPORT_LINKS_ONLY` in its own build dir and exports the links of every conf for several aggregate sizes |

Things that matter:

- **The links depend only on the set-up, not on the solve.** Set-up runs separately for the V-cycle and K-cycle solves.
  Its RNG (`static std::mt19937` in `setUpPhase`, seeded by rank) carries over between calls, so the V-cycle and K-cycle links differ.
  The `setup` files from `ExportCoarseLinks` are **byte-identical** to the `Vcycle` files of a normal run (checked for 4x4 and 8x8).
- **Writer bug, already fixed: don't go back to a collective subarray file view.** The first version used
  `MPI_File_set_view` + `MPI_File_write_all` and intermittently corrupted every rank's region except rank 0's when the file already existed
  (Open MPI, rank-agglomeration case). The current version deletes the old file first and writes each row with an independent
  `MPI_File_write_at` at explicit offsets.
- **Verification already done:** using `StoreMatrices` (which writes D_c through the existing `write_D` probing code), D_c rebuilt in Python from
  G1/G2/G3 matched `Dc_matrix.bin` with max |diff| = 0.0 on 2x2, 4x2 and 4x4 ranks (the last with rank agglomeration, 2x2 blocks).
  The check script was not kept: rebuild D_c with the formula above, putting the hop signs in by hand.

## 4. Setup used for all runs

64x64 lattice, β = 4, m0 = -0.1023, tm = 0, csw = 0, 2 levels, Nv = 5 test vectors, 2x2 MPI ranks, 8 SAP blocks per rank and direction
(as in `run_test.sh`). Aggregate sizes 4x4, 8x8 and 16x16 give coarse lattices of 16x16, 8x8 and 4x4 blocks.

- **Ensemble:** `~/Documents/LowModesExperiments/confs/b4_64x64/m-01023/`, 282 configs, ids 0 to 281.
  Conf 0 is byte-identical to `confs/b4_64x64/2D_U1_Ns64_Nt64_b40000_m-01023_0.ctxt`, used in the single-conf analysis.
- **MPI on the original machine:** `/usr/lib64/openmpi/bin` was not on PATH; the script adds it if `mpirun` is missing.

## 5. Data (not in git: `python_analysis/` is gitignored)

- `python_analysis/G{1,2,3}_level1_{Vcycle,Kcycle}_64x64.bin`: conf 0, 4x4 aggregates, from a normal run. Used by `coarse_links_svd.ipynb`.
- `python_analysis/ensemble_links/b{4,8,16}/G{1,2,3}_conf<id>.bin`: the whole ensemble (728 MB). Used by `coarse_links_svd_ensemble.ipynb`.
  `svd_b<bs>.npz` in the same folder caches the singular values.
- **Regenerate the ensemble data** from the repo root with `./run_ensemble_links.sh`. It takes about 7 min with 4 concurrent jobs and resumes, skipping existing outputs.
  `ENSEMBLE`, `OUT`, `BLOCK_SIZES`, `NV`, `M0` and `JOBS` can be overridden from the environment. N must match `NS/NT` in `CMakeLists.txt` (64).
- **Regenerate the single-conf files** with a normal 2-level run (`run_test.sh` with BSIZE=4, NV=5), copying the `G*_level1_*` files into `python_analysis/`.

## 6. Notebooks (repository root)

- `coarse_links_svd.ipynb`: one configuration.
  - **Functions:** `load_links`, `get_link(name, x, t, mu)`, `low_rank_link(name, x, t, mu, k)`.
  - **Plots:** singular values and rank-k error at one block; heat maps of |M|, |M_k| and the residual; spectra and errors over all blocks; per-block error map.
- `coarse_links_svd_ensemble.ipynb`: all configurations and aggregate sizes.
  - **Functions:** the same, with `(bs, conf)` as extra arguments.
  - **Checks:** rank and γ5 checks over the ensemble.
  - **Plots:** spectra and rank-k error per aggregate size; conf 0 against the ensemble range; Monte Carlo history.
  - **`RUN_PRODUCTION = True`** reruns the script from the notebook.

## 7. Results so far

Exact properties, on every block of every configuration, for all three aggregate sizes:

1. **Coarse γ5-hermiticity:** A = γ5 A† γ5 and C_μ(x+μ) = γ5 B_μ(x)† γ5 (residuals ≤ 1e-15), with γ5 = diag(1_Nv, -1_Nv).
   **G3 is redundant:** it has exactly the singular values of G2, one block over.
2. **rank B_μ = rank C_μ = min(b, 2Nv)** for aggregates of side b: 4 (4x4), 8 (8x8), 10 (16x16, full).
   - **Explanation:** a hop out of the block goes through one of the b sites on the block face, and each carries the rank-1 Wilson projector
     (1 ∓ γ_μ)/2 times a U(1) phase.
   - **Consequence:** a rank-b SVD of B and C is exact.
3. **A(x) is always full rank (10),** and its singular values flatten as the aggregates grow.

Median relative Frobenius error ||M - M_k||_F / ||M||_F over all blocks and configurations (μ = 0; μ = 1 is statistically the same):

| k | A 4x4 | A 8x8 | A 16x16 | B 4x4 | B 8x8 | B 16x16 |
|---|---|---|---|---|---|---|
| 1 | 0.85 | 0.91 | 0.93 | 0.67 | 0.61 | 0.62 |
| 2 | 0.67 | 0.82 | 0.86 | 0.26 | 0.23 | 0.34 |
| 3 | 0.54 | 0.73 | 0.79 | 0.037 | 0.10 | 0.17 |
| 4 | 0.41 | 0.64 | 0.72 | exact | 0.019 | 0.073 |
| 5 | 0.32 | 0.55 | 0.64 | exact | 6.8e-3 | 0.039 |
| 7 | 0.15 | 0.37 | 0.47 | exact | 2.9e-4 | 8.1e-3 |
| 9 | 0.033 | 0.19 | 0.26 | exact | exact | 5.0e-4 |

**Single conf vs ensemble: the single-conf conclusions hold.**
- **A(x):** conf 0 is within about 1σ of the ensemble everywhere. The configuration-to-configuration spread is tiny (σ ≈ 1e-3).
- **B:** conf 0 sits on the low-error side for 8x8 and 16x16 at some k (down to the 1st percentile, about 10–15% below the mean).
  With 16x16 aggregates each conf has only 16 blocks, so this is noisy.
- **Monte Carlo history:** no drift or outliers.

**Solver behaviour on conf 0** (full `main`, FGMRES + AMG):

| Aggregate | V-cycle | K-cycle |
|---|---|---|
| 4x4 | 15 iterations | 15 iterations |
| 8x8 | 178 iterations | 156 iterations |
| 16x16 | FGMRES returned NaN after 712 s; coarse GMRES hit its 4000-iteration cap on 999/1000 calls | did not converge (residual 0.01) |

## 8. Open issues (not investigated)

- **16x16 solver failure:** the coarse system has 160 unknowns, fewer than the coarse GMRES restart length of 400, so GMRES should solve it exactly.
  Suspected cause: an unhandled breakdown in the coarse FGMRES. This is a hypothesis.
- **Single-rank runs crash:** 1x1 rank runs abort with heap corruption (`malloc`) right after reading the parameters. The original binary does too.
- **`main.cpp` runs plain GMRES (100 x 1000):** about 55 s per run, and it never converges on this ensemble.
- **Unverified suspicion, `include/mpi_setup.h` around line 110:** `rcl_x = rcl / mpi::coarse_ranks_x; rcl_t = rcl % mpi::coarse_ranks_t;`.
  The first line looks like it should divide by `coarse_ranks_t`. It only matters for non-square coarse rank grids.

## 9. Possible next steps

- **Rebuild D_c with low-rank links** (B and C at rank ≤ b, which is lossless; A at various k). Compare its spectrum and low modes with the exact D_c,
  and measure the coarse-solve iteration count and the FGMRES + AMG iteration count.
- **Test the rank formula min(b, 2Nv)** by varying Nv: for example Nv = 2 or 3 with 4x4 aggregates should give rank 4 and 4 (full) or 6.
- **Repeat the analysis for other masses / β**, or with clover or twisted mass. These change only A, since the clover term is site-local.
- **Debug the 16x16 coarse-solver failure.**

## 10. History of this thread

1. Added the export of G1/G2/G3 and verified it against `write_D`. Found and fixed the MPI-IO corruption.
2. Single-conf SVD notebook. Found the exact rank 4 of B and C, the γ5 relation, and that A doesn't compress.
3. Ensemble (282 confs) x aggregate sizes 4, 8, 16, with the links-only build. Confirmed rank = min(b, 2Nv); the single-conf results hold.
4. Moved the notebooks and the script to the repo root (data stays in the gitignored `python_analysis/`), and wrote these notes.
