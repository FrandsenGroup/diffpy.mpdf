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

### Packaging
- `pyproject.toml` declares its build system and dependencies.
- GitHub Actions run the tests on Linux and Windows with conda-forge.

## 1.0.4.2
- Last release before this changelog.
