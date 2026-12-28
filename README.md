# HiGHS in Rust

**Experimental.** This branch is a port of TurboHiGHS to Rust. The maintained solver is the C++ on
[`master`](https://github.com/mark-lawrenson/TurboHiGHS): use that one unless you want to work on the
port. TurboHiGHS is itself an experimental fork of [HiGHS](https://github.com/ERGO-Code/HiGHS).

## What it matches

The port follows `master` at `335906cf3` (`PORT_BASE`), algorithm by algorithm. In 36 comparisons on
development files, at 1, 4 and 8 threads, it took the same path as the C++: the same status, objective,
bounds, nodes and LP iterations.

It does not have what `master` gained after that commit:

- `981e6b816`, `c541699c6` and `22c11b791` allow for rounding errors and tolerances in presolve and in
  the proof that a MIP is unbounded. Without them this port can give a wrong answer that `master` no
  longer gives.
- `001bbdc84` and `aeb7cf3a5` add subtour rows for tours and routes.

## What isn't shown yet

- The [mip-torture](https://github.com/mark-lawrenson/mip-testbench) gates have not been run on this
  version of the port, so its answers have had less checking than those of `master`.
- There is no measured claim about its speed. In exploratory runs on a few small models it was slower
  than the C++ built with GCC.
- Rust ends the program when memory runs out. C++ HiGHS can return a memory limit with its best solution.
- It has been run on Linux x86-64 only. It type-checks for macOS and iOS.

## Build and test

```sh
cargo build --workspace --release --locked
cargo test --workspace --release --locked -- --test-threads=1
target/release/highs-rs check/instances/afiro.mps
tools/install.sh --prefix DIR      # the executable, the C library and its package files
```

`highs` is the solver, `cli` the command line, and `worker` speaks the mip-torture worker protocol: set
`MT_CANDIDATE` to `target/release/highs-rs-worker` in a directory of its own. `--features
highs/highsint64` makes `HighsInt` 64-bit, as the C++ `HIGHSINT64` build option does.

## Interfaces

The shared integration suite of mip-torture runs on an installed copy through
[`tools/integration/adapter.py`](tools/integration/adapter.py). At 1 and at 8 threads, on Linux:

| Interface | Result |
| --- | --- |
| LP by simplex, IPX, PDLP and HiPO; MIP by simplex, IPX and HiPO | pass |
| C API, highspy and Rust API: interrupts, solutions from a callback, getters inside a logging callback | pass |
| CVXPY; highspy in one process with OR-Tools | pass |
| C# (interrupt and cancellation), Fortran, `highs-sys` | pass |
| Installed package: `find_package`, moved prefix, pkg-config | pass |
| CMake build tree, `FetchContent`, `add_subdirectory` | not supported: Cargo builds the port |
| A build without HiPO | not supported |
| C++ `Highs` class | not supported |
| Cost of a callback at every simplex iteration | not measured |

The packages of other platforms and of package managers have not been tried.

A callback differs from the C++ in one way. It can call getters on the solver that is calling it, but
they read a copy made when the call began, and it can't change the solver: a setter returns an error, or
raises one in Python. In Rust, `Highs::set_callback_with_highs` gives the callback that copy.

## Unsafe code

The solver crate denies `unsafe` and allows it block by block, in 12 files on hot paths where a bounds
check cost measurable time. Each block says why it holds. The [C library](compat/README.md) and the
Python module have unsafe code at their boundary, and `mach/` has one system call for Apple systems.

See [test coverage](TESTS.md) and the [porting guide](PORTING.md).
