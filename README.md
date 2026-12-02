# Systolic Array Performance Simulator (C++20)

A cycle-approximate C++20 performance model for a configurable $R \times C$ systolic matrix-multiplication accelerator. It models tile partitioning, on-chip scratchpad capacity, off-chip DRAM bandwidth vs. on-chip SRAM bandwidth, double-buffering overlap, partial-sum (`PSUM`) traffic across `Weight-Stationary` and `Output-Stationary` dataflows, Roofline bounds, and CSV telemetry export.

## Build & Run

```bash
# Build simulator
clang++ -std=c++20 -O3 -Wall -Wextra systolic_sim.cpp -o systolic_sim

# Build and run unit tests
clang++ -std=c++20 -O2 -Wall -Wextra test_systolic_sim.cpp -o test_systolic_sim
./test_systolic_sim

# Compare Weight-Stationary vs. Output-Stationary on a K-split shape
./systolic_sim --compare-dataflow --sram-kb 64 --sram-bw-gbps 256 --m 64 --k 4096 --n 64

# Export CSV rows for parameter sweeps
./systolic_sim --csv --m 128 --k 4096 --n 4096 --dataflow ws > results.csv
