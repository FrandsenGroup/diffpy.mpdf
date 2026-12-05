# Changelog

## 1.1.0 (unreleased)

### Changed results (read before upgrading)
- (filled in as the output-changing fixes land)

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

### Packaging
- `pyproject.toml` declares its build system and dependencies.
- GitHub Actions run the tests on Linux and Windows with conda-forge.

## 1.0.4.2
- Last release before this changelog.
