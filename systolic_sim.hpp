#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

enum class DataflowMode {
    WeightStationary,
    OutputStationary
};

inline const char* to_string(DataflowMode mode) {
    switch (mode) {
        case DataflowMode::WeightStationary:
            return "Weight-Stationary (WS)";
        case DataflowMode::OutputStationary:
            return "Output-Stationary (OS)";
    }
    return "Unknown";
}

inline const char* to_short_tag(DataflowMode mode) {
    switch (mode) {
        case DataflowMode::WeightStationary:
            return "ws";
        case DataflowMode::OutputStationary:
            return "os";
    }
    return "unk";
}

struct HardwareConfig {
    int array_rows = 16;
    int array_cols = 16;
    double freq_ghz = 1.0;
    double dram_bw_gbps = 67.0;
    double sram_bw_gbps = 256.0;
    size_t sram_bytes = 256 * 1024;
    size_t elem_bytes = 2;
    size_t psum_bytes = 4;
    bool double_buffer = true;
    DataflowMode dataflow = DataflowMode::WeightStationary;
};

struct LayerShape {
    int M = 128;
    int K = 4096;
    int N = 4096;
};

struct SimStats {
    uint64_t total_cycles = 0;
    uint64_t compute_cycles = 0;
    uint64_t dram_stall_cycles = 0;
    uint64_t sram_psum_stall_cycles = 0;
    uint64_t sram_psum_transfer_cycles = 0;
    uint64_t active_macs = 0;
    uint64_t dram_read_bytes = 0;
    uint64_t dram_write_bytes = 0;

    uint64_t psum_stationary_pe_steps = 0;
    uint64_t psum_sram_writes = 0;
    uint64_t psum_sram_reads = 0;
    uint64_t psum_sram_write_bytes = 0;
    uint64_t psum_sram_read_bytes = 0;
};

struct RooflineMetrics {
    double peak_gflops = 0.0;
    double arithmetic_intensity = 0.0;
    double ridge_point = 0.0;
    double roofline_attainable_gflops = 0.0;
    double achieved_gflops = 0.0;
    std::string bound;
};

inline RooflineMetrics compute_roofline(const HardwareConfig& cfg, const SimStats& s) {
    RooflineMetrics rm;
    const double macs_per_cycle = static_cast<double>(cfg.array_rows) * cfg.array_cols;
    rm.peak_gflops = 2.0 * macs_per_cycle * cfg.freq_ghz;

    const double total_flops = 2.0 * static_cast<double>(s.active_macs);
    const double total_dram_bytes =
        static_cast<double>(std::max<uint64_t>(1ULL, s.dram_read_bytes + s.dram_write_bytes));
    rm.arithmetic_intensity = total_flops / total_dram_bytes;

    const double safe_bw = std::max(1e-9, cfg.dram_bw_gbps);
    rm.ridge_point = rm.peak_gflops / safe_bw;
    rm.roofline_attainable_gflops =
        std::min(rm.peak_gflops, rm.arithmetic_intensity * cfg.dram_bw_gbps);

    const double elapsed_seconds =
        (s.total_cycles > 0 && cfg.freq_ghz > 0.0)
            ? (static_cast<double>(s.total_cycles) / (cfg.freq_ghz * 1e9))
            : 0.0;
    rm.achieved_gflops =
        (elapsed_seconds > 0.0) ? ((total_flops / 1e9) / elapsed_seconds) : 0.0;

    rm.bound = (rm.arithmetic_intensity < rm.ridge_point) ? "memory-bound" : "compute-bound";
    return rm;
}

class SystolicSimulator {
public:
    explicit SystolicSimulator(const HardwareConfig& cfg) : cfg_(cfg) {}

    SimStats run(const LayerShape& layer) const {
        SimStats stats;
        const double dram_bytes_per_cycle = std::max(1e-9, cfg_.dram_bw_gbps / cfg_.freq_ghz);
        const double sram_bytes_per_cycle = std::max(1e-9, cfg_.sram_bw_gbps / cfg_.freq_ghz);

        const size_t effective_sram = cfg_.double_buffer
                                          ? std::max<size_t>(64, cfg_.sram_bytes / 2)
                                          : std::max<size_t>(64, cfg_.sram_bytes);

        const int tm = std::max(1, std::min(layer.M, cfg_.array_rows * 4));
        const int tn = std::max(1, std::min(layer.N, cfg_.array_cols * 4));

        const size_t c_tile_bytes = static_cast<size_t>(tm) * tn * cfg_.elem_bytes;
        const size_t per_k_bytes = static_cast<size_t>(tm + tn) * cfg_.elem_bytes;

        int tk = 1;
        if (effective_sram > c_tile_bytes + per_k_bytes && per_k_bytes > 0) {
            size_t budget_for_k = effective_sram - c_tile_bytes;
            tk = static_cast<int>(std::max<size_t>(1, budget_for_k / per_k_bytes));
            tk = std::min(tk, layer.K);
        }

        const int num_m_tiles = (layer.M + tm - 1) / tm;
        const int num_n_tiles = (layer.N + tn - 1) / tn;
        const int num_k_tiles = (layer.K + tk - 1) / tk;

        uint64_t compute_cursor = 0;
        uint64_t dma_cursor = 0;
        uint64_t sram_cursor = 0;

        for (int mi = 0; mi < num_m_tiles; ++mi) {
            int cur_m = std::min(tm, layer.M - mi * tm);
            for (int ni = 0; ni < num_n_tiles; ++ni) {
                int cur_n = std::min(tn, layer.N - ni * tn);

                const uint64_t c_bytes = static_cast<uint64_t>(cur_m) * cur_n * cfg_.elem_bytes;
                const uint64_t psum_tile_bytes =
                    static_cast<uint64_t>(cur_m) * cur_n * cfg_.psum_bytes;
                stats.dram_write_bytes += c_bytes;

                int n_passes = (cur_n + cfg_.array_cols - 1) / cfg_.array_cols;
                int m_passes = (cur_m + cfg_.array_rows - 1) / cfg_.array_rows;
                uint64_t array_passes = static_cast<uint64_t>(m_passes) * n_passes;

                for (int ki = 0; ki < num_k_tiles; ++ki) {
                    int cur_k = std::min(tk, layer.K - ki * tk);

                    uint64_t a_bytes = static_cast<uint64_t>(cur_m) * cur_k * cfg_.elem_bytes;
                    uint64_t b_bytes = static_cast<uint64_t>(cur_k) * cur_n * cfg_.elem_bytes;
                    stats.dram_read_bytes += (a_bytes + b_bytes);

                    uint64_t tile_psum_read_bytes = 0;
                    uint64_t tile_psum_write_bytes = 0;

                    stats.psum_stationary_pe_steps +=
                        static_cast<uint64_t>(cur_k) * array_passes;

                    if (cfg_.dataflow == DataflowMode::WeightStationary) {
                        if (num_k_tiles > 1) {
                            if (ki > 0) {
                                stats.psum_sram_reads += array_passes;
                                stats.psum_sram_read_bytes += psum_tile_bytes;
                                tile_psum_read_bytes += psum_tile_bytes;
                            }
                            if (ki + 1 < num_k_tiles) {
                                stats.psum_sram_writes += array_passes;
                                stats.psum_sram_write_bytes += psum_tile_bytes;
                                tile_psum_write_bytes += psum_tile_bytes;
                            }
                        }
                    } else {
                        if (array_passes > 1 && num_k_tiles > 1) {
                            if (ki > 0) {
                                stats.psum_sram_reads += array_passes;
                                stats.psum_sram_read_bytes += psum_tile_bytes;
                                tile_psum_read_bytes += psum_tile_bytes;
                            }
                            if (ki + 1 < num_k_tiles) {
                                stats.psum_sram_writes += array_passes;
                                stats.psum_sram_write_bytes += psum_tile_bytes;
                                tile_psum_write_bytes += psum_tile_bytes;
                            }
                        }
                    }

                    const uint64_t psum_read_cycles = static_cast<uint64_t>(
                        std::ceil(static_cast<double>(tile_psum_read_bytes) / sram_bytes_per_cycle));
                    const uint64_t psum_write_cycles = static_cast<uint64_t>(
                        std::ceil(static_cast<double>(tile_psum_write_bytes) / sram_bytes_per_cycle));
                    const uint64_t tile_sram_psum_cycles = psum_read_cycles + psum_write_cycles;
                    stats.sram_psum_transfer_cycles += tile_sram_psum_cycles;

                    const int fill_drain = cfg_.array_rows + cfg_.array_cols;
                    const uint64_t tile_compute = array_passes * static_cast<uint64_t>(cur_k) +
                                                  static_cast<uint64_t>(fill_drain);
                    const uint64_t tile_macs =
                        static_cast<uint64_t>(cur_m) * cur_k * cur_n;
                    const uint64_t tile_dram_cycles = static_cast<uint64_t>(
                        std::ceil(static_cast<double>(a_bytes + b_bytes) / dram_bytes_per_cycle));

                    uint64_t dma_done = 0;
                    uint64_t sram_load_done = 0;
                    uint64_t compute_start = 0;
                    uint64_t compute_end = 0;
                    uint64_t sram_store_done = 0;

                    if (cfg_.double_buffer) {
                        dma_done = dma_cursor + tile_dram_cycles;
                        dma_cursor = dma_done;

                        uint64_t sram_read_start = std::max(sram_cursor, compute_cursor);
                        sram_load_done = sram_read_start + psum_read_cycles;

                        compute_start = std::max({compute_cursor, dma_done, sram_load_done});
                        compute_end = compute_start + tile_compute;

                        uint64_t sram_write_start = std::max(sram_load_done, compute_end);
                        sram_store_done = sram_write_start + psum_write_cycles;
                        sram_cursor = sram_store_done;
                    } else {
                        uint64_t dma_start = std::max({compute_cursor, dma_cursor, sram_cursor});
                        dma_done = dma_start + tile_dram_cycles;

                        sram_load_done = dma_done + psum_read_cycles;
                        compute_start = sram_load_done;
                        compute_end = compute_start + tile_compute;

                        sram_store_done = compute_end + psum_write_cycles;
                        dma_cursor = sram_store_done;
                        sram_cursor = sram_store_done;
                    }

                    uint64_t total_wait_before_compute =
                        (compute_start > compute_cursor) ? (compute_start - compute_cursor) : 0;

                    if (total_wait_before_compute > 0) {
                        if (dma_done >= sram_load_done) {
                            stats.dram_stall_cycles += total_wait_before_compute;
                        } else {
                            stats.sram_psum_stall_cycles += total_wait_before_compute;
                        }
                    }

                    if (sram_store_done > compute_end) {
                        stats.sram_psum_stall_cycles += (sram_store_done - compute_end);
                    }

                    stats.compute_cycles += tile_compute;
                    stats.active_macs += tile_macs;
                    compute_cursor = std::max(compute_end, sram_store_done);
                }
            }
        }

        const uint64_t write_cycles = static_cast<uint64_t>(
            std::ceil(static_cast<double>(stats.dram_write_bytes) / dram_bytes_per_cycle));
        stats.total_cycles = std::max({compute_cursor, dma_cursor, sram_cursor}) + write_cycles;

        return stats;
    }

private:
    HardwareConfig cfg_;
};