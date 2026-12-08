# CTensor++

A C++20 version of ctensor. It is a templated `Tensor<T>` class with shared ownership of
the data buffer, so views keep their data alive, and move semantics, so returning a
tensor does not copy it.

The C version at the repository root is the reference. Every C test is ported here and
must pass against this version.

## Build

```bash
make test       # build and run the test suite
make memcheck   # run the tests with AddressSanitizer and UBSan
make clean      # remove build artifacts
```

Run these from `cpp/`, or from the repository root with `make -C cpp <target>`.

## Layout

```
include/    headers (the Tensor<T> class)
tests/      test programs, one per file
build/      compiled tests (not committed)
```

Tests named `test_*.cpp` must exit 0. Tests named `fail_*.cpp` check error paths and
must exit non-zero, like the mismatch tests in the C version.
