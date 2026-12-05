# Instructions for Claude

- Follow the development standard in `CONTRIBUTING.md` for every change:
  strict typing (pyright strict, zero errors), object-oriented design with
  separation of concerns, no monolithic classes or methods, and many small
  files (file ≤ 250 lines, class ≤ 150, function ≤ 40, ≤ 5 parameters).
- The binding reference is `mvAutoFollow/docs/03-entwicklungsstandards.md`;
  cross-module interfaces are defined in `mvAutoFollow/docs/02-schnittstellen.md`.
- Plans live in `docs/` (German, numbered `NN-thema.md`); code and docstrings are English.
- When touching an existing file that violates the limits, bring it into line
  or record why not.
- npArtNet is published on PyPI: every change must be backwards compatible
  (no removed or renamed public names, unchanged signatures, defaults and
  behaviour; deprecate before removing; existing tests stay green unchanged).
