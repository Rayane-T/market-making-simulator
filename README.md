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

## Use it from Python

You need Python 3.12 or newer.

```sh
pip install '.[test]'
python -m pytest
```

```python
import mms

book = mms.OrderBook()
book.submit(1, mms.Side.SELL, mms.OrderType.LIMIT, price=100, quantity=5)
book.submit(2, mms.Side.BUY, mms.OrderType.MARKET, price=0, quantity=3)
# [Accepted(id=2), Trade(maker_id=1, taker_id=2, ..., price=100, quantity=3)]
```

For large simulations, `OrderBook.process` applies a NumPy array of requests in
one call and returns the events as an array. See `help(mms.OrderBook.process)`.

## Contribute

Format C++ code with `clang-format` 18 before pushing. The GitHub checks use the
same version.
