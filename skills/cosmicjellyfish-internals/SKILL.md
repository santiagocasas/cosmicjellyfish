---
name: cosmicjellyfish-internals
description: "Authoritative internals map for the CosmicJellyfish cosmology Fisher-forecast package. Use whenever working inside the cosmicjellyfish repo: adding or editing survey specification YAMLs (photometric, spectroscopic, IM, CMB), wiring a new surveyName branch, adding photometric systematics (photo-z shift/stretch per bin, shear multiplicative bias m, intrinsic alignments), loading n(z) from external tables, extending Fisher machinery (priors, fixed/marginalised parameters, external covariance, reparametrisation), GCsp intermediate H/DA/fs8 forecasts, probe combinations (GCph+WL = 3x2pt), tests, or docs. Also answers 'where/how does cosmicjellyfish do X' questions with exact paths and gotchas."
---

# CosmicJellyfish internals — extension map

Purpose: stop re-exploring. This skill encodes where things live, how the
machinery actually behaves, and the exact steps for the common extension tasks.
Deviations from the obvious design are called out as GOTCHAS because they cause
silent wrong answers.

Run commands: `uv sync --extra dev`, `uv run pytest`, `make run-checks`
(Black line length 100; ruff 115; isort black profile). Tests are `tests/*_test.py`.

## 0. Where everything is

- Repo: `<root>/cosmicjellyfish` (git worktree of `main`); siblings `cfp-dev`
  (`dev`), `cfp-paper`, `cfp-survey`. Package: `cosmicjellyfish/cosmicjellyfish/`.
- `configs/config.py` — YAML loading, derived keys, free-parameter wiring.
- `configs/default_survey_specifications/` — shipped YAMLs (first search path).
- `configs/other_survey_specifications/` — fallback search path.
- `configs/external_data/` — package-data ASCII tables (e.g. `lumratio_file.dat`).
- `LSSsurvey/` — photo_window.py (n(z)), photo_obs.py (C_ell), photo_cov.py
  (noise+covmat), spectro_obs.py, gcsp_intermediate.py, spectro_modes.py,
  jaxcosmo_photo.py / jaxcosmo_spectro.py (JAX twins).
- `fishermatrix/` — cosmicfish.py (assembly/compute), derivatives.py, jaxcosmo_derivatives.py.
- `analysis/` — fisher_matrix.py (object, add, inverse), fisher_operations.py.
- `cosmology/nuisance.py` — bias models, IA, luminosity ratio, IM noise.

## 1. Survey specs: loading and registration

Single entry point `config.init(...)`, called by `FisherMatrix.__init__` under
`cfg._CONFIG_INIT_LOCK`.

- Search order per probe: `specs_dir/<name>.yaml`, then
  `configs/other_survey_specifications/<name>.yaml`. On `FileNotFoundError` it
  WARNS and silently falls back to `Euclid-Photometric-ISTF-Pessimistic` /
  `Euclid-Spectroscopic-ISTF-Pessimistic` unless `fail_on_specs_not_found=True`.
- Probe names are plain file stems: `settings["survey_name_photo"]`,
  `survey_name_spectro`, `survey_name_radio_IM` (set `False` to skip a probe).
- `FisherMatrix(..., specifications={...})` is applied LAST via shallow
  `specs.update(dict)` — top-level keys only, replaces whole nested blocks.
  (Deep merge was deliberately removed: duplicated bias keys.)
- `surveyName` dispatch (config.py ~456-632): `available_survey_names =
  ["Euclid","SKAO","DESI","Planck","Rubin"]`, substring branches (`"SKA" in
  surveyName`, ...). A new survey name with no branch only gets the Euclid
  default YAML plus user `specifications`. Registering a survey = add an
  `if "<Name>" in surveyName:` branch that sets the probe file stems + append
  the name to `available_survey_names`.

Derived keys added automatically in `create_ph_dict`:
`z_bins_WL/GCph` (fallback `z_bins_ph`), `ngal_sqarmin_*`,
`ngalbin_* = ngal_sqarmin/nbins * sr` (EQUAL per-bin counts — NOT the integral
of n(z); per-bin n_eff must be handled explicitly), `binrange_* = range(1, N)`
(bins are 1-INDEXED everywhere), `z0 = zm/sqrt(2)`, `fsky_*` from
`area_survey_*` via `upm.sqdegtofsky`.

Photo YAML schema (see `Euclid-Photometric-Paper-Pessimistic.yaml`):
`z_bins_GCph/WL`, `zm`, `ngamma`, `ngal_sqarmin_GCph/WL`, `photo_z_params
{fout, co, cb, sigma_o, sigma_b, zo, zb}`, `fsky_*`, `lmin/lmax_GCph`, `lmax_WL`,
`ellipt_error`, `kmax`, `vary_ph_bias` (FD step for all bias params),
`vary_IA_pars` (dict or scalar step), `ph_bias_model` + `ph_bias_parametrization`
(binned → generated `b1..bN`, fiducial sqrt(1+0.5 zbar)), `IA_params
{IA_model: eNLA, AIA, betaIA, etaIA}`.

### Recipe: add a survey specification (checklist)

1. YAML in `configs/default_survey_specifications/` (or `other_` if experimental).
2. Probe-specific plumbing if the model is new (n(z) table, new nuisance group).
3. `surveyName` branch + `available_survey_names` entry in `config.py` (or always
   pass explicit `survey_name_photo/spectro` + `specifications`).
4. Extend `tests/survey_specs_test.py` lists (`PHOTO_FILES`, `SPECTRO_FILES`,
   `IM_FILES`) — they load every shipped YAML and check key consistency.
5. Add a row to the "Shipped survey files" tables in
   `docs/source/comprehensive_guide.md` (anchor `(survey-files)=`).
6. `CHANGELOG.md` entry; run a smoke Fisher (see `tests/conftest.py` fixture style).
7. If package data (new n(z) table), add the glob to
   `[tool.setuptools.package-data]` in `pyproject.toml`.

## 2. n(z) and photo-z

- n(z) is analytic Smail only: `LSSsurvey/photo_window.py::GalaxyPhotoDist`
  (`dNdz`, `n_i` top-hat, `ngal_photoz` = two-Gaussian p(z_p|z) convolved
  analytically with erf, per-bin `norm`/`norm_ngal_photoz` on a 1000-pt grid).
  JAX twin: `jaxcosmo_photo.py::JaxPhotoObservable._ngal`.
- Photo-z shift/stretch = `photo_z_params` (`zo/zb` shifts, `co/cb` stretches).
  They are in `cfg.photoparams` and therefore vary if listed in `freepars`, but
  there is NO `vary_photo_z` hook and NO per-bin Δz_i parameterisation.
- No ASCII n(z) table loader exists. Pattern to copy: `Nuisance.luminosity_ratio`
  reads `settings["external_data_dir"]/lumratio_file.dat`. `configs/external_data/`
  is already package-data; `install_external_data.py` shows the download pattern.
  (nofz_ska1_5000.dat is downloaded but never read — dead legacy.)
- TABULATED n(z) WITHOUT A LOADER: the built-in model can reproduce binned n(z)
  tables if bin edges are FREE (not equal-count) and zm, ngamma, sigma_o/b are fit.
  Roman DC1 (`challenge1.nz`) is matched EXACTLY (max |diff| ~1e-13): z0=0.166
  (zm=0.166*sqrt2=0.23476), ngamma=0.721, sigma_b=sigma_o=0.05 (x(1+z)),
  zo=zb=0, co=cb=1, edges [0, .43, .64, .84, 1.06, 1.31, 1.64, 2.17, 4.0]
  (i.e. DC1 was generated with this very model). `fout` is degenerate when
  sigma_o=sigma_b and zo=zb (set 0). Beware local minima: a bad start gives a 2%
  fit that looks plausible; check the residual goes to ~0.
  Script: `scripts/validation/fit_roman_dc1_nz.py`. Try this before writing a loader.
- Explicit bias fiducials: `ph_bias_model: binned` with `generate_bias_keys: false`
  and explicit `b1..bN` values in the YAML table (`keystr: b`) — `config.py`
  ~758-772 then uses the YAML values instead of sqrt(1+0.5 zbar).
- Per-bin Δz recipe: add `DZ_i` to the photo parameter group, shift
  `n_i(z) -> n_i(z - DZ_i)` inside `ngal_photoz` (renormalise per bin, clip z<0),
  mirror in the JAX twin, wire steps in `config.init`.

## 3. Photometric systematics — current state

| systematic | exists? | where | notes |
|---|---|---|---|
| photo-z shift/stretch (global) | yes | `photo_window.py::ngal_photoz`; JAX `jaxcosmo_photo.py` | params `zo/zb/co/cb`; no per-bin Δz; no auto-free hook |
| intrinsic alignments | yes (eNLA only) | `cosmology/nuisance.py::Nuisance.IA` | `AIA,betaIA,etaIA`; C_IA=0.0134(1+z_piv); lumratio factor; free via `vary_IA_pars` |
| linear bias per bin | yes | `nuisance.gcph_bias` applied in `photo_obs.genwindow` | `binned` → `b1..bN`; free via `vary_ph_bias` |
| multiplicative shear bias m | NO | greenfield | hook: `photo_obs.lensing_kernel` (W^WL) + GGL scaling in `computecls`, JAX twin, and `photo_cov` if noise must scale |
| per-bin Δz | NO | see §2 recipe | |
| GGL pair exclusion / per-pair ℓ caps | NO | `photo_obs` masks per observable type only | needs a pair-mask layer |
| Gaussian nuisance priors | not built-in | add prior Fisher with `fisher_matrix.__add__` | see §4 |
| n_eff ≠ n̄ (shape-noise weighting) | NO | `photo_cov.getclsnoise` uses `ngalbin_*` directly | `ellipt_error^2/ngalbin` |

Shear bias math to implement: `C_ij^εε -> (1+m_i)(1+m_j) C_ij^εε`;
`C_ij^gε` (lens i, source j) `-> (1+m_j) C_ij^gε`; `C^gg` unchanged.
Provide analytic derivatives (the FD default will otherwise be slow and noisy).

Derivatives: FD is the default (`fishermatrix/derivatives.py`, classes
`3PT/4PT_FWD/STEM/POLY`, step = relative `freeparams[par]`). Exact derivatives go
in `special_deriv_function(par)`; JAX AD providers exist in
`jaxcosmo_derivatives.py` and are selectable.

## 4. Fisher machinery — what you can and cannot do

- Assembly: `FisherMatrix.compute()` → `photo_LSS_fishermatrix_einsum`
  (`F_pq = Σ_ℓ (ℓ+½)Δℓ Tr[C⁻¹C_,p C⁻¹C_,q]`, per-ℓ Gaussian, pinv per block);
  `pk_LSS_Fisher`/`fisher_per_bin` for GCsp; `CMB_fishermatrix`.
- Priors: NO built-in precision matrix. Build a prior Fisher (`1/σ²` diagonal or
  any correlated block over nuisance params) and add:
  `fisher_matrix.__add__` zero-pads missing parameters; precedent
  `scripts/utilities/fisher/add_scalar_prior_to_fisher.py`.
- Fixed parameters: delete rows/cols with `eliminate_columns_rows` /
  `eliminate_parameters` (conditioning). Marginalisation is different:
  `marginalise` / `marginalise_over` (inverse-block). `reshuffle` extracts a
  sub-block; `reparametrise(fisher, J, names)` does `Jᵀ F J`; `jacobian_from_function`
  supplies J by FD or JAX.
- External covariance (e.g. CosmoCov/DC1 G+NG over a binned 3x2pt vector): NOT
  supported. The only seam is `photo_LSS_fishermatrix_einsum(noisy_cls=None,
  covmat=..., derivs=...)` with a per-ℓ list matching the `cols` order of
  `photo_cov.get_covmat`. A binned-vector Fisher needs a new layer:
  F = Dᵀ C⁻¹ D over the full data vector, with inversion via the correlation
  matrix `C⁻¹ = Λ(ΛCΛ)⁻¹Λ`, `Λ=diag(C_ii^-1/2)`.
- Degenerate blocks: `gcsp_intermediate.GCspIntermediateForecast.binned_constraints`
  shows the correlation-normalised pseudo-inverse + `σ=inf` for null modes.

## 5. GCsp (spectroscopic) and intermediate forecasts

YAML keys: `spec_sigma_dz(-type: constant|z-dependent)`, `area_survey_spectro`,
`kmin_GCsp`/`kmax_GCsp`, `z_bins_sp` {bin: [lo, hi]}, `dndOmegadz` {bin: n(z)},
`sp_bias_model: linear_log` + `sp_bias_parametrization.linear_log.lnbg_i`,
`shot_noise_model/parametrization` (`Ps_i`), `nonlinear_model: rescale_sigma_pv`.

Pipeline: `spectro_obs.ComputeGalSpectro` (q_par=H/H_fid, q_perp=D_A/D_A,fid,
BAO 1/(q²_par q_perp), Kaiser `b+fμ²`, with `just_rsd=True` → `1+βμ²`, FoG,
dewiggling) → `gcsp_intermediate.GCspIntermediateForecast` (params omegab,h,
omegam,ns + per-bin lnDA_i,lnH_i,lnfs8_i,lnbs8_i,Ps_i; JAX AD or FD;
`marginalize` drops lnbs8/Ps; `project` = reparametrise JᵀFJ) →
`binned_constraints` → `{"H": {z,fiducial,sigma}, "DA": {...}, "fs8": {...}}`.
Validation target structure matches Wang22 Table 3 (H(z)s, D_A(z)/s, fσ8, β).

GOTCHA: shipped YAMLs set `vary_sigmap`/`vary_sigmav` but the code reads
`rescale_sigmap`/`rescale_sigmav` inside `activate_terms` — the σ_p/σ_v rescaling
is dormant. Don't assume those booleans free the parameters.

GOTCHA: `dndOmegadz` values are used directly as n̄ per deg²; counts that were
published without observational efficiency must be scaled down by hand.

## 6. Observables and combinations

- `observables=["GCph","WL"]` in ONE `compute()` call IS the 3x2pt vector: GG,
  LL and the galaxy–shear cross are all computed. There is no `"3x2pt"` string.
  Output tag `obstring="GCphWL"`.
- GCsp/IM cannot be combined with photo probes in one call; compute each Fisher
  and add them (`fisher_matrix.__add__`, zero-padding by parameter name).
- Spectro modes normalised by `spectro_modes.resolve_spectro_observables` →
  `gg`/`II`/`Ig`/`joint`; `["GCsp","IM"]` is a deprecated cross-only alias.
- CMB probes only with `surveyName="Planck"` (`CMB_cov.CMBCov`).

## 7. Tests and docs

- Fixtures: `tests/conftest.py` (`photo_fisher_matrix`, `computecls_fid`,
  `photo_cov_cached`, `spectro_fisher_matrix`; they pass `specs_dir`
  `"cosmicjellyfish/configs/default_survey_specifications/"`).
- Hard-coded Fisher numbers live in `tests/cosmicfish_test_photo.py`; schema
  checks in `tests/survey_specs_test.py` (list-based). Photo parity tests:
  `photo_obs_test.py`, `photo_cov_extra_test.py`, `jaxcosmo_photo_parity_test.py`,
  `survey_observables_validation_test.py`.
- Docs: MyST Markdown; `docs/source/comprehensive_guide.md` holds the shipped
  survey tables; per-topic pages are listed in `docs/source/user_guide.md`'s
  toctree (`survey_validation` is the model for a new validation page with
  `_static/<topic>/*.png`). Build is strict: `sphinx -W --keep-going`.
  API pages are autosummary-generated from docstrings.

## 8. Gotcha checklist (things that silently produce wrong numbers)

1. Bins are 1-indexed (`binrange = range(1, N)`); templates index `[i-1]`.
2. `ngalbin_*` assumes EQUAL galaxy counts per bin from a single `ngal_sqarmin`.
   Different per-bin densities → supply per-bin values yourself.
3. `specifications={...}` is a shallow update.
4. A YAML alone does not register a survey name; unknown names fall back to Euclid.
5. Shape noise uses `ellipt_error^2/ngalbin` — there is no `n_eff` concept.
6. No pair-level masks or per-pair ℓ caps; only probe-level `lmin/lmax_*`.
7. No external/binned data covariance; per-ℓ Gaussian covmat only.
8. Priors are a Fisher-addition idiom, not a config feature.
9. Optional backends (camb/class) must be imported lazily.
10. Never commit results, caches, chains, or benchmark outputs.

## 9. Worked example: Roman forecasts (why this skill exists)

Concrete needs of the Roman HLIS task, mapped to the code:
- DC1 n(z) (8 bins) → NO loader needed: the built-in Smail + two-Gaussian photo-z model reproduces
  it exactly (fit with `scripts/validation/fit_roman_dc1_nz.py`, §2).
- Status (Phase A done): `Roman-Photometric-HLIS-Medium-DC1.yaml` and
  `Roman-Spectroscopic-HLSS-Wang22.yaml` live in `other_survey_specifications/`, the `Roman` branch
  is in `config.py`, tests extended, and `scripts/validation/run_survey_forecasts.py` has the
  `roman-photo`, `roman-spectro`, `roman-combined` cases plus matched-ell variants. The harness
  exposes `build_fisher`, `compute_case_fisher` and `load_case_fisher` (full Fisher incl.
  nuisances, files in `<output_dir>/fishers`); `notebooks/10-Roman-vs-Euclid.ipynb` uses them with
  per-cell `RUN_*` switches and only library analysis tools (`fisher_operations`, `fishconsumer`,
  `CosmicFish_FisherAnalysis`) with shared axis ranges. Still open: IA pivot (§3), Phases B-D.
- Per-bin Δz_i and shear m_i → new photo systematic group + analytic derivatives (§3).
- lens=source with one n_eff per bin (41.3/8 arcmin⁻²) → per-bin density override (§8.2).
- GGL pair exclusions + ℓ≤2887 GGL cap → pair-mask layer (§3 table).
- Gaussian priors σ(Δz)=0.002, σ(m)=0.005 → prior Fisher addition (§4).
- Case C/N fixed parameters → `eliminate_*` (§4).
- DC1 CosmoCov G+NG validation → new binned-covariance Fisher layer (§4).
- Survey registration + docs table + tests (§1 recipe).
Full implementation brief: `NancyGraceRoman/roman_cosmicjellyfish_specs.md`;
DC1 data: `NancyGraceRoman/roman_cpip_data_challenge/` (needs `git reset` +
`git lfs pull` to restore the missing `cov_dc1` files).
