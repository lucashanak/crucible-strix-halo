# cmake: charter

Parts of `CMakeLists.txt` for the two-device split (`engine/split/README.md`).

## Interface

- `split_tests.cmake`: tests of the shared layer.
- `split_nemochonk.cmake`: tests of the Nano split.
- `split_flashnext_tus.cmake`: the kernel object of the Flash-Next split.
- `split_flashnext.cmake`: tests of the Flash-Next split.

## Invariants

- A host test is a `ctest` test. A GPU test has a target of its own, is not
  part of the default build and is not in `ctest`.
- The Qwen4 build takes no split object.
