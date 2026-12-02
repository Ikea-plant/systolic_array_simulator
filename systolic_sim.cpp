#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

struct HardwareConfig {
    int array_rows = 16;
    int array_cols = 16;
    double freq_ghz = 1.0;
    double dram_bw_gbps = 67.0;     // Off-chip DRAM bandwidth (GB/s)
    double sram_bw_gbps = 256.0;    // On-chip SRAM scratchpad bandwidth (GB/s)
    size_t sram_bytes = 256 * 1024;
    size_t elem_bytes = 2;          // FP16 / BF16 input/weight/output bytes
    size_t psum_bytes = 4;          // FP32 partial-sum / accumulator bytes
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

                    // Attribute pre-compute stalls to whichever resource finished later
                    if (total_wait_before_compute > 0) {
                        if (dma_done >= sram_load_done) {
                            stats.dram_stall_cycles += total_wait_before_compute;
                        } else {
                            stats.sram_psum_stall_cycles += total_wait_before_compute;
                        }
                    }

                    // Also count post-compute PSUM SRAM write-back if it extends past compute_end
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

struct CliOptions {
    HardwareConfig cfg;
    LayerShape layer;
    bool compare_dataflows = false;
};

void print_usage() {
    std::cout
        << "Usage: ./systolic_sim [options]\n"
        << "  --dataflow <ws|os>   Select dataflow mode (default: ws)\n"
        << "  --compare-dataflow   Run both WS and OS side by side\n"
        << "  --sram-kb <N>        Total SRAM in KB (default: 256)\n"
        << "  --bw-gbps <F>        DRAM bandwidth in GB/s (default: 67.0)\n"
        << "  --sram-bw-gbps <F>   SRAM bandwidth in GB/s (default: 256.0)\n"
        << "  --freq-ghz <F>       Clock frequency in GHz (default: 1.0)\n"
        << "  --m <N>              Matrix M dimension (default: 128)\n"
        << "  --k <N>              Matrix K dimension (default: 4096)\n"
        << "  --n <N>              Matrix N dimension (default: 4096)\n"
        << "  --no-db              Disable double-buffering overlap\n";
}

bool parse_args(int argc, char** argv, CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage();
            return false;
        } else if (arg == "--dataflow") {
            const char* v = need_val("--dataflow");
            if (!v) return false;
            std::string mode = v;
            if (mode == "ws" || mode == "WS") {
                opts.cfg.dataflow = DataflowMode::WeightStationary;
            } else if (mode == "os" || mode == "OS") {
                opts.cfg.dataflow = DataflowMode::OutputStationary;
            } else {
                std::cerr << "Invalid --dataflow value: " << mode << " (use ws or os)\n";
                return false;
            }
        } else if (arg == "--compare-dataflow") {
            opts.compare_dataflows = true;
        } else if (arg == "--sram-kb") {
            const char* v = need_val("--sram-kb");
            if (!v) return false;
            opts.cfg.sram_bytes = static_cast<size_t>(std::strtoull(v, nullptr, 10)) * 1024ULL;
        } else if (arg == "--bw-gbps") {
            const char* v = need_val("--bw-gbps");
            if (!v) return false;
            opts.cfg.dram_bw_gbps = std::strtod(v, nullptr);
        } else if (arg == "--sram-bw-gbps") {
            const char* v = need_val("--sram-bw-gbps");
            if (!v) return false;
            opts.cfg.sram_bw_gbps = std::strtod(v, nullptr);
        } else if (arg == "--freq-ghz") {
            const char* v = need_val("--freq-ghz");
            if (!v) return false;
            opts.cfg.freq_ghz = std::strtod(v, nullptr);
        } else if (arg == "--m") {
            const char* v = need_val("--m");
            if (!v) return false;
            opts.layer.M = std::max(1, std::atoi(v));
        } else if (arg == "--k") {
            const char* v = need_val("--k");
            if (!v) return false;
            opts.layer.K = std::max(1, std::atoi(v));
        } else if (arg == "--n") {
            const char* v = need_val("--n");
            if (!v) return false;
            opts.layer.N = std::max(1, std::atoi(v));
        } else if (arg == "--no-db") {
            opts.cfg.double_buffer = false;
        } else {
            std::cerr << "Unknown flag: " << arg << "\n";
            print_usage();
            return false;
        }
    }
    return true;
}

void print_report(const HardwareConfig& cfg, const LayerShape& layer, const SimStats& s) {
    double peak_macs = static_cast<double>(s.total_cycles) * cfg.array_rows * cfg.array_cols;
    double util = (peak_macs > 0.0) ? (100.0 * static_cast<double>(s.active_macs) / peak_macs) : 0.0;

    std::cout << "=== " << to_string(cfg.dataflow)
              << " | Layer (" << layer.M << "x" << layer.K << "x" << layer.N << ") ===\n"
              << "  Total cycles             : " << s.total_cycles << "\n"
              << "  Compute cycles           : " << s.compute_cycles << "\n"
              << "  DRAM stall cycles        : " << s.dram_stall_cycles << "\n"
              << "  SRAM PSUM xfer cycles    : " << s.sram_psum_transfer_cycles << "\n"
              << "  SRAM PSUM stall cycles   : " << s.sram_psum_stall_cycles << "\n"
              << "  MAC utilization          : " << std::fixed << std::setprecision(2) << util << "%\n"
              << "  PE stationary PSUM ops   : " << s.psum_stationary_pe_steps << "\n"
              << "  SRAM PSUM writes (ops)   : " << s.psum_sram_writes
              << " (" << s.psum_sram_write_bytes << " bytes)\n"
              << "  SRAM PSUM reads  (ops)   : " << s.psum_sram_reads
              << " (" << s.psum_sram_read_bytes << " bytes)\n\n";
}

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return 1;
    }

    if (opts.compare_dataflows) {
        for (DataflowMode mode : {DataflowMode::WeightStationary, DataflowMode::OutputStationary}) {
            HardwareConfig c = opts.cfg;
            c.dataflow = mode;
            SystolicSimulator sim(c);
            SimStats s = sim.run(opts.layer);
            print_report(c, opts.layer, s);
        }
    } else {
        SystolicSimulator sim(opts.cfg);
        SimStats s = sim.run(opts.layer);
        print_report(opts.cfg, opts.layer, s);
    }

    return 0;
}