# market-making-simulator

A market-making simulator built around a C++20 matching engine.

## Build and test

You need CMake 3.25 or newer, Ninja, and GCC or Clang with C++20 support. The
first configure downloads Catch2, the test library.

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

The `debug` preset turns on the address and undefined-behaviour sanitizers. Use
`release` for an optimised build.

Format C++ code with `clang-format` 18 before pushing. The GitHub checks use the
same version.
