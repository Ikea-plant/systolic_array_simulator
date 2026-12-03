# C++20 Systolic Array Performance Simulator

A lightweight C++20 cycle-approximate simulator for evaluating matrix-multiplication (`M x K x N`) execution on a configurable $R \times C$ systolic array. It models tile sizing (`tm`, `tn`, `tk`), double-buffering overlap, off-chip DRAM bandwidth vs. on-chip SRAM scratchpad bandwidth, partial-sum (`PSUM`) movement across `Weight-Stationary` and `Output-Stationary` dataflows, Roofline classification, and CSV telemetry output.

## Repository Layout

* `systolic_sim.hpp` — Core configuration structs, `SystolicSimulator`, and `compute_roofline`
* `systolic_sim.cpp` — CLI flag parser, text/CSV report formatting, and entry point
* `test_systolic_sim.cpp` — Unit tests covering Roofline bounds, double-buffering, SRAM `PSUM` traffic, and ridge-point math
* `Makefile` — Build and test targets for `clang++` on macOS/Linux

## Build & Run

```bash
make            # Build ./systolic_sim (-std=c++20 -O3)
make test       # Build and run ./test_systolic_sim
make clean      # Remove build artifacts and results.csv
