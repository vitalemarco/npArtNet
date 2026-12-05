# Contributing

This project follows the shared development standard of the mvAutoFollow
module family (mvAutoFollow, multiPose3D, npLightingFixture, npArtNet).
The binding reference (German) is
[mvAutoFollow/docs/03-entwicklungsstandards.md](https://github.com/vitalemarco/mvAutoFollow/blob/main/docs/03-entwicklungsstandards.md);
this file is its English summary. Standard version 1, 2026-12-05.

## Strict typing

- `pyright` in `strict` mode for package, tests and examples (Python 3.10
  target); zero errors required. Packages ship `py.typed`.
- Annotate every function and method, including `__init__`, private helpers,
  callbacks and `-> None`.
- No `Any` except at documented third-party boundaries, wrapped in an adapter.
- Suppress only with rule name and reason: `# pyright: ignore[reportXxx]  # why`.
- Abstract parameter types (`Sequence`, `Mapping`), concrete return types;
  `Enum`/`Literal`/`Final` instead of magic values; `Protocol` for interfaces.
- NumPy arrays as `NDArray[np.float64]` etc., shape and unit in the docstring.
- No untyped dictionaries as data carriers; use dataclasses.

## Object orientation and separation of concerns

- One class, one responsibility; the name states it.
- Layers: domain (pure, no I/O) → application (use cases) → adapters (file
  formats, devices, network) → UI. Dependencies point inwards only and are
  guarded by architecture tests.
- Composition over inheritance; abstractions as `Protocol`; at most one level
  of own class hierarchy.
- Constructor injection; no mutable globals, no singletons, no import side effects.
- Value objects as `@dataclass(frozen=True, slots=True)` validated in `__post_init__`.
- Facades only compose. Library cores never import Qt.
- Package-specific exception hierarchy; `logging`, never `print`, in library code.

## Small files, classes and methods

Many small, well-named files beat a few large ones.

| Unit | Target | Hard limit |
| --- | --- | --- |
| File | ≤ 150 lines | 250 lines |
| Class | ≤ 100 lines, ≤ 7 public methods | 150 lines |
| Function / method | ≤ 20 lines | 40 lines |
| Parameters (excluding `self`) | ≤ 4 | 5, then a parameter object |
| Nesting depth | ≤ 2 | 3 |
| Cyclomatic complexity | ≤ 6 | 10 |

- One public class per file (small closely related types may share it).
- Packages by feature, not by technical kind; `__init__.py` only re-exports.
- Tests mirror the package layout: `tests/<package>/test_<module>.py`.

## Documentation and tests

- Code, identifiers, docstrings and README in English (NumPy docstring style);
  planning documents in `docs/` in German.
- Tests run without hardware and deterministically (injectable clock, camera,
  detector, network).

## Existing code and published APIs

New code complies immediately. Existing code is brought into line whenever a
file is changed, or in dedicated refactoring work. Published APIs (npArtNet on
PyPI) keep their import paths, signatures, defaults and behaviour; splits are
internal with re-exports.
