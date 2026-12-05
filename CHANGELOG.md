# Changelog

## 1.1.0 (unreleased)

### Changed results (read before upgrading)
- **r grid.** `MPDFcalculator.calc` now returns the mPDF exactly on
  `rmin + k*rstep` (k = 0..n, last point <= rmax). Before, when 4 A
  (`extendedrmin`) was not a multiple of rstep (e.g. rstep = 0.03), every
  returned r was shifted off that grid (0.01, 0.04, ... instead of 0, 0.03,
  ...), the number of points could be off by one (the "operands could not be
  broadcast together with shapes (N+1,) (N,)" error), and the odd extension
  of f(r) in the termination was silently skipped. With rstep = 0.01 and
  rmin <= 4 A, results are unchanged (to ~1e-10).
- **High-r windows.** The calculation now always starts at r = 0, so the
  termination and form-factor convolutions see all of f(r) instead of treating
  it as zero below rmin - 4 A. For an r window such as 35-45 A with qmax = 25
  this changes f(r) by up to 0.4% and d(r) by up to 2%; the window now equals
  the same r range of a full 0-45 A calculation exactly.
- **`MagStructure.Uiso` now follows the atomic PDF convention.** It is the
  displacement parameter of each magnetic ion, so a pair has a peak width
  sigma = sqrt(2 Uiso) (it was sqrt(Uiso)). The refined Uiso of the magnetic
  ion from an atomic PDF fit can be used directly. The default changed from
  0.01 to 0.005, so the default peak width is unchanged. **Uiso values from
  older fits must be halved** to reproduce the same mPDF.
- **MPDFtransformer polynomial correction.** The weights of the two
  neighboring polynomial degrees were swapped, and when
  rpoly*qmaxinst/pi was a whole number both were zero, so the correction was
  silently off. Normalized mPDFs from `MPDFtransformer` therefore change for
  any rpoly > 0. `rpoly = 0` still switches the correction off.
- **`calculateMagScatt`** returned S(Q) - 1 and I(Q) too small by a factor
  sqrt(2/pi) = 0.80; with qmin > 0 its first point was set to zero.
- **`calculate_ordered_moment`** uncertainties were wrong by a factor g|S|/2
  (the partial derivatives lacked g|S|/2 and the correlation-length factor).
  The moment now uses the mean g and mean spin magnitude, like
  `calculate_ordered_scale`, so the two functions are inverses (this changes
  the moment only for structures whose spins differ in g or length).

### Fixed
- The termination of the mPDF for qmin > 0 and the odd extension of f(r) in
  the termination and form-factor convolutions (PRs #25, #26).
- The test runner (`python -m diffpy.mpdf.tests.run`) ran no tests; it now
  discovers every test module. pytest also collects them.
- `__version__` was empty; it now comes from the package metadata.
- `MagStructure.makeSpecies` passed its arguments to `MagSpecies` in the
  wrong positions and always raised `TypeError`.
- `MagSpecies(latVecs=...)` stored the lattice in `ff` and never set
  `latVecs`.
- `MagStructure.makeGfactors` ignored a user-supplied `g` (it used `gS+gL`),
  disagreeing with `makeKfactors`; `calcNetMag` now also uses `g`.
- `MagStructure.getCoordsFromSpecies` compared the atoms array with itself, so
  species with mismatched atoms and spins were not skipped.
- `MagStructure.calcMagneticAtomRatio` raised `AttributeError` when no
  structure was set instead of printing its message.
- `magutils.spinsFromAtoms` printed the wrong position for unmatched atoms.
- `MPDFcalculator.calc(correlationMethod='full')` no longer modifies
  `magstruc.spins` (it could be left modified if the calculation failed).
- `MPDFcalculator.calc` raises a clear `ValueError` when no MagStructure is
  set. The docstring of `correlationMethod='auto'` described the rule
  backwards (the code uses 'full' for xi <= 5 A).
- `calculatemPDF`: a zero peak width (Uiso = 0) divided by zero; the Gaussian
  broadening kernel was cut at +-3 A, which truncated widths above ~1 A.
- `window_Lorch` divided by zero at Q = 0.
- `magutils.gauss` (3D-mPDF) had the wrong normalization (s^2.5 instead of
  s^3); this changes only the overall scale of the 3D-mPDF. It is also
  vectorized.
- `estimate_effective_xi` takes a `seed` for reproducible results.

### Added
- `MPDFcalculator.calc(r=...)` returns the mPDF on any r grid (e.g. the data
  grid): exactly at multiples of rstep, linearly interpolated elsewhere.
- `calc(both=True)` returns an `MPDFResult` namedtuple
  `(r, normalized, unnormalized)`; it unpacks as before.
- `MPDFcalculator.rgrid()` now returns exactly the grid used by `calc()`.

### Guards against silent mistakes
- Assigning to a misspelled attribute of `MagSpecies`, `MagStructure`,
  `MPDFcalculator`, `MPDFtransformer` or `MPDF3Dcalculator` (e.g.
  `mstruc.calcList = [0]` instead of `calcIdxs`) now raises a
  `NewAttributeWarning` with a "did you mean ...?" suggestion. To attach your
  own attributes on purpose: `warnings.simplefilter('ignore',
  diffpy.mpdf.NewAttributeWarning)`.
- `MagSpecies` warns when `S` is given explicitly but the spin vectors (from
  `basisvecs`) have a different length: the basis-vector length, not `S`,
  sets the spin size. New option `normalize_basisvecs=True` rescales the spins
  to length `S`. Structures from `create_from_mcif` are not checked (their
  spins come from the mcif moments).
- `MPDFtransformer(ff2scale=None)` is the new default and means "fit the
  form-factor scale"; the fit is now repeated on every `getmPDF()` call
  (before, the fitted value replaced the request, so later calls silently
  reused it). Any positive value is used as given. `ff2scale=0` still fits
  but is deprecated. `getmPDF(type=...)` raises `ValueError` for an unknown
  type.
- Unknown `correlationMethod` / `linearTermMethod` strings warn before falling
  back to the defaults.
- Warnings that used to be printed on every call (structure too small for
  rmax, complex spins, missing form factor, damping-matrix advice) are issued
  with `warnings.warn`, so they appear once instead of in every fit
  iteration. `runChecks()` reports are unchanged.
- Documented: `paraScale` has no effect on the normalized mPDF; the meaning of
  `rpoly` (0 switches the correction off; use <= 0.5 for difference data);
  the sqrt(2/pi) normalization of `fourierTransform` and the sine/cosine
  transforms; that `S` does not set the spin length.
- `MPDFcalculator.__repr__` shows the main parameters.
- `generateScaledSpins` with a damping matrix no longer emits a
  divide-by-zero RuntimeWarning; `np.trapz` deprecation warnings are gone.

### Performance
Results are unchanged (to ~1e-11 relative, rounding only). Times for MnO
(20,800 atoms, rmax = 30 A, qmax = 25) on the development machine:

| Operation | 1.0.4 | 1.1.0 |
|---|---|---|
| `calc()` | 5.1 ms | 1.8 ms |
| `calc(both=True)` | 8.5 ms | 2.2 ms |
| `calc()`, 16 origins | 60 ms | 8.6 ms |
| `calc(correlationMethod='full')`, 1 origin | 59 ms | 2.5 ms |
| `calc(correlationMethod='full')`, 16 origins | 1.6 s | 29 ms |
| `MPDFtransformer.getmPDF()` (Q grid of 3,900 points) | 0.72 s | 0.05 s |

- `calculatemPDF` sums all pairs at once (with `np.bincount`) and caches the
  pair geometry (distances, directions, bins), keyed on the exact atom
  positions; fits that change only spins, scales or widths reuse it.
- `calculateDr` caches the self-convolution of the form factor and the
  terminated paramagnetic term, keyed on the exact inputs.
- The termination kernel (including a Q-space window) is cached.
- `correlationMethod='full'` terminates once, after averaging the origins
  (termination is linear, so the result is the same), and
  `generateScaledSpins` computes distances vectorized.
- `cosTransformDirectIntegration` / `sinTransformDirectIntegration` (used by
  `MPDFtransformer`) use an angle-addition recurrence instead of evaluating
  cos(qr) for every (q, r).
- `magutils.ups` (3D-mPDF) is vectorized (~250x faster).
- New `magutils.terminate_mpdf(r, fr, qmin, qmax, qwindow, qgrid)` applies
  the Q-space termination to any mPDF, and `calculatemPDF(...,
  terminate=False)` skips it.
- Coincident atoms (distance 0 from an origin) are skipped instead of making
  the whole mPDF NaN.

### Packaging
- `pyproject.toml` declares its build system and dependencies.
- GitHub Actions run the tests on Linux and Windows with conda-forge.

## 1.0.4.2
- Last release before this changelog.
