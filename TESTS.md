# Coverage of the fork's `check/` suite

`check/` at `PORT_BASE` has 1,020 Catch2 cases, counted by name over all build options.
1,010 of them have a Rust test: in the module of the same name under `highs/tests/check`,
in `test_node_lp` and `test_mip_search`, or beside the private code that they test in
`highs/src`. This compares names. It doesn't prove that every assertion is equivalent.

On Linux x86-64 with default features, 1,041 `check` tests and 86 library tests pass and none
fail. That leaves out three registered `check` tests, which solve `sp150x300d`, a
model that this project keeps for benchmarks. Skip them by name:
`highs_callback_mip_user_solution`, `highs_callback_mip_user_set_solution` and
`highs_callback_mip_user_set_partial_solution`.

## Ten C++ cases have no Rust test

| Case | Reason |
| --- | --- |
| `TestHighsExternalDeps.cpp` `HighsExternalDeps-reload` | It loads a shared extras library with `dlopen`. Rust builds the extras in. |
| `TestThrow.cpp` `ThrowCatch` | It catches C++ exception types and calls no HiGHS code. |
| `TestCallbacks.cpp` `highs-memory-limit-keeps-incumbent` | It throws `std::bad_alloc`. Rust ends the program when memory runs out. |
| `TestOutOfMemory.cpp`, seven cases | The same. |

## Registered cases can cover only part of the C++ test

These are counted as matched above. The list was made for an earlier `PORT_BASE`.

| Cases | Difference or condition |
| --- | --- |
| `TestBasisSolves.cpp` `basis-solves` | Nine null-pointer `REQUIRE`s have no equivalent with non-null Rust slices. |
| `TestRunData.cpp` `highs-timer-monotonic` | Rust uses `Instant` in place of the C++ `wall_clock::is_steady` assertion. The clock-index and solve checks remain. |
| `TestPresolve.cpp`, `TestQpSolver.cpp`, `TestQpOracle.cpp` | `--features hipo` adds HiPO to solver lists used by 11 presolve tests, 14 QP solver tests and `hessian-oracle-primal1`. It also enables the HiPO block in `test-qp-terminations`. |
| `TestCrossover.cpp` `issue-3459`, `TestSpecialLps.cpp` `LP-425` | `--features hipo` selects the C++ HiPO branches. The default run selects the alternatives. |
| `TestHighsParallel.cpp` `AffinityReducedCoreCount` | Linux only, returns early without `taskset`. The Windows implementation is the other definition of this case. |
| `TestPdlp.cpp` `pdlp-distillation-lp` | Rust covers the CPU definition. The alternative needs CUDA. |
| `TestHighsVersion.cpp` `sizeof-highs-int`, `TestMipSolver.cpp` `MIP-integrality` | Rust uses 32-bit `HighsInt`, so the `HIGHSINT64` branches do not run. |
| `TestHipo.cpp` `test-hipo-serial-blas`, `test-hipo-ordering-stop`, `test-hipo-linear-solver` | These return early without OpenBLAS, without both METIS and AMD, or on factor initialization failure, respectively. `HighsExternalDeps-openblasThreads` also returns early without BLAS. These runtime guards do not count as nextest skips. |
| `TestMipSolver.cpp` `get-integrality` | The C++ body is empty. Rust checks column types after set, mask and range edits and verifies that rejected slices preserve the original and presolved models. |

## Inactive source cases are not counted

`TestHighsParallel.cpp` disables `MatrixMultOmp` and `FibonacciTasksOmp` with
`#if 0`. The remaining 11 are commented out:

| Source | Inactive cases |
| --- | --- |
| `TestFilereader.cpp` | `filereader-comment` |
| `TestLpModification.cpp` | `issue-3476` |
| `TestLpSolvers.cpp` | `highs-debug-level` |
| `TestMipSolver.cpp` | `MIP-rowless`, `MIP-2084`, `mip-sub-solver-time`, `unresolved-infeasible-or-unbounded`, `large-int-bounds` |
| `TestPresolve.cpp` | `test-fuzzing` |
| `TestPresolveRules.cpp` | `test-weakly-dominated-col-upper` |
| `TestQpSolver.cpp` | `issue-2894` |

## Other `check/` programs are separate from Catch2

The C++ reference's `check/CMakeLists.txt` also drives its CLI. On Linux x86-64 with `FAST_BUILD`,
all tests and exact iterations enabled, it defines 193 instance runs: 20 LPs and
10 MIPs at five settings each, 10 MIPs at three solver-selection strategies and
13 PDLP runs without presolve. All 193 passed at `16899a710`, an earlier version of
the port, and have not been run since. They are separate from the Rust `check` registrations.

Run `tools/cli.sh` from the root to exercise the CLI-only registrations in
`check/cli-tests.cmake` against the release `highs-rs`. CMake needs no native
compiler and does not build anything. CTest gets a 300-second timeout per process. `tools/cli.sh -N` lists
the cases and `tools/cli.sh -R '^afiro' --output-on-failure` selects one model.

The other entry points from the C++ reference test bindings or CUDA, outside the native Rust API:

- `TestCAPI.c` (26 calls from `main`), `TestFortranAPI.f90` and `TestCSharpCancellation.cs`.
- `pythontest.py`, `test_highspy_hipo.py`, `interfaces/pulp_smoke.py` and `interfaces/pyomo_smoke.py`.
- `interfaces/rust` uses the external `highs` and `highs-sys` crates to test the installed C++ library.
- `cublas_example.cpp` and `cublas_gpu_start.cpp` require CUDA.

The C library has its own [consumer tests](compat/README.md), which include `TestCAPI.c`.
