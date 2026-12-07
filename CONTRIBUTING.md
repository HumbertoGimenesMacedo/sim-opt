# Contributing to SimOpt

Thank you for your interest. SimOpt is the reference implementation of a doctoral thesis and a
published article, so its first duty is to stay faithful to them. Contributions that make it
faster, clearer, better tested or easier to use are very welcome; changes to the methods
themselves need a reference that justifies them.

## Asking and reporting

- **Questions** and **bug reports**: open an [issue](https://github.com/HumbertoGimenesMacedo/sim-opt/issues/new/choose)
  with the matching template. For a bug, attach the `run.json` of the run (it holds the resolved
  configuration and the build) and the command you ran.
- **Security problems**: never in a public issue; see [`SECURITY.md`](SECURITY.md).

## Building and testing

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset debug   && cmake --build --preset debug   && ctest --preset debug   # sanitizers
```

The Python package and its tests:

```bash
pip install -e python
SIMOPT_EXE=build/release/simopt python -m unittest discover -s python/tests
```

Continuous integration runs the same on Linux (GCC, Clang, sanitizers) and Windows (MSYS2).

## Proposing a change

1. Open an issue first for anything beyond a small fix, so we can agree on the approach.
2. Keep each pull request to one topic, with tests for new behaviour.
3. Follow the layering in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): each layer depends
   only on the ones below, and algorithms never do I/O.
4. **Do not change the methods.** SOR, AF1/ADI, GMRES, ARTEA, IGD, IBFGS and the conditions H.8,
   H.12 and H.13 are those of the thesis. A new parameter value for the `recommended` preset needs
   a study in [`experiments/`](experiments) and an entry in [`docs/PARAMETERS.md`](docs/PARAMETERS.md).
5. Performance claims need a measurement: the same configuration, interleaved repeats, the
   median, and the machine and build.
6. Code: C++23, no allocation inside the iteration loop, formatted by clang-format 19.1.7 with the
   repository's `.clang-format` (`pip install clang-format==19.1.7`, then `clang-format -i` on the
   files you changed). CI checks the formatting, runs clang-tidy with `.clang-tidy`, and reports the
   coverage of the tests (job summary and the `coverage-report` artifact).

By contributing you agree that your contribution is licensed under the [MIT License](LICENSE).
Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
