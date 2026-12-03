#include "systolic_sim.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {

bool approx_equal(double a, double b, double tol = 1e-3) {
    return std::fabs(a - b) <= tol;
}

void test_decode_is_memory_bound() {
    HardwareConfig cfg;
    cfg.array_rows = 16;
    cfg.array_cols = 16;
    cfg.freq_ghz = 1.0;
    cfg.dram_bw_gbps = 67.0;

    SystolicSimulator sim(cfg);
    LayerShape decode{1, 4096, 4096};
    SimStats stats = sim.run(decode);
    RooflineMetrics rm = compute_roofline(cfg, stats);

    assert(stats.total_cycles > 0);
    assert(stats.active_macs == 1ULL * 4096ULL * 4096ULL);
    assert(rm.arithmetic_intensity < rm.ridge_point);
    assert(rm.bound == "memory-bound");
}

void test_double_buffer_reduces_or_matches_cycles() {
    HardwareConfig db_cfg;
    db_cfg.double_buffer = true;
    db_cfg.sram_bytes = 256 * 1024;
    db_cfg.dram_bw_gbps = 67.0;

    HardwareConfig no_db_cfg = db_cfg;
    no_db_cfg.double_buffer = false;

    LayerShape layer{128, 4096, 4096};
    SimStats db_stats = SystolicSimulator(db_cfg).run(layer);
    SimStats no_db_stats = SystolicSimulator(no_db_cfg).run(layer);

    assert(db_stats.total_cycles <= no_db_stats.total_cycles);
}

void test_small_sram_increases_psum_sram_traffic() {
    HardwareConfig small_sram;
    small_sram.sram_bytes = 64 * 1024;
    small_sram.dataflow = DataflowMode::WeightStationary;

    HardwareConfig large_sram = small_sram;
    large_sram.sram_bytes = 4 * 1024 * 1024;

    LayerShape layer{64, 4096, 64};
    SimStats small_stats = SystolicSimulator(small_sram).run(layer);
    SimStats large_stats = SystolicSimulator(large_sram).run(layer);

    assert(small_stats.psum_sram_writes >= large_stats.psum_sram_writes);
    assert(small_stats.psum_sram_write_bytes >= large_stats.psum_sram_write_bytes);
}

void test_roofline_peak_and_ridge_point() {
    HardwareConfig cfg;
    cfg.array_rows = 16;
    cfg.array_cols = 16;
    cfg.freq_ghz = 1.0;
    cfg.dram_bw_gbps = 64.0;

    SimStats dummy;
    dummy.active_macs = 1024;
    dummy.dram_read_bytes = 256;
    dummy.dram_write_bytes = 0;

    RooflineMetrics rm = compute_roofline(cfg, dummy);
    assert(approx_equal(rm.peak_gflops, 512.0));
    assert(approx_equal(rm.ridge_point, 8.0));
    assert(approx_equal(rm.arithmetic_intensity, (2.0 * 1024.0) / 256.0));
    assert(rm.bound == "compute-bound");
}

}  // namespace

int main() {
    test_decode_is_memory_bound();
    test_double_buffer_reduces_or_matches_cycles();
    test_small_sram_increases_psum_sram_traffic();
    test_roofline_peak_and_ridge_point();

    std::cout << "All systolic simulator unit tests passed.\n";
    return 0;
}