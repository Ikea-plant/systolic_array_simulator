#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct HardwareConfig {
    int array_rows = 16;
    int array_cols = 16;
    double freq_ghz = 1.0;
    double dram_bw_gbps = 67.0;
    size_t sram_bytes = 256 * 1024;
    size_t elem_bytes = 2;
    bool double_buffer = true;
};

struct LayerShape {
    int M = 128;
    int K = 4096;
    int N = 4096;
};

struct SimStats {
    uint64_t total_cycles = 0;
    uint64_t compute_cycles = 0;
    uint64_t mem_stall_cycles = 0;
    uint64_t active_macs = 0;
    uint64_t dram_read_bytes = 0;
    uint64_t dram_write_bytes = 0;
};

class SystolicSimulator {
public:
    explicit SystolicSimulator(const HardwareConfig& cfg) : cfg_(cfg) {}

    SimStats run(const LayerShape& layer) const {
        SimStats stats;
        const double bytes_per_cycle = std::max(1e-9, cfg_.dram_bw_gbps / cfg_.freq_ghz);

        // Split SRAM in half when double-buffering is enabled (ping-pong buffers)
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

        for (int mi = 0; mi < num_m_tiles; ++mi) {
            int cur_m = std::min(tm, layer.M - mi * tm);
            for (int ni = 0; ni < num_n_tiles; ++ni) {
                int cur_n = std::min(tn, layer.N - ni * tn);

                uint64_t c_bytes = static_cast<uint64_t>(cur_m) * cur_n * cfg_.elem_bytes;
                stats.dram_write_bytes += c_bytes;

                for (int ki = 0; ki < num_k_tiles; ++ki) {
                    int cur_k = std::min(tk, layer.K - ki * tk);

                    uint64_t a_bytes = static_cast<uint64_t>(cur_m) * cur_k * cfg_.elem_bytes;
                    uint64_t b_bytes = static_cast<uint64_t>(cur_k) * cur_n * cfg_.elem_bytes;
                    stats.dram_read_bytes += (a_bytes + b_bytes);

                    int n_passes = (cur_n + cfg_.array_cols - 1) / cfg_.array_cols;
                    int m_passes = (cur_m + cfg_.array_rows - 1) / cfg_.array_rows;
                    int fill_drain = cfg_.array_rows + cfg_.array_cols;

                    uint64_t tile_compute =
                        static_cast<uint64_t>(m_passes) * n_passes * cur_k + fill_drain;
                    uint64_t tile_macs =
                        static_cast<uint64_t>(cur_m) * cur_k * cur_n;
                    uint64_t tile_mem = static_cast<uint64_t>(
                        std::ceil(static_cast<double>(a_bytes + b_bytes) / bytes_per_cycle));

                    uint64_t dma_start = 0;
                    uint64_t dma_done = 0;
                    uint64_t compute_start = 0;

                    if (cfg_.double_buffer) {
                        // Prefetch can overlap with prior compute; compute cannot start until
                        // both prior compute finishes and this tile's DMA finishes.
                        dma_start = dma_cursor;
                        dma_done = dma_start + tile_mem;
                        compute_start = std::max(compute_cursor, dma_done);
                        dma_cursor = dma_done;
                    } else {
                        // Single-buffer / serialized DMA before compute
                        dma_start = std::max(compute_cursor, dma_cursor);
                        dma_done = dma_start + tile_mem;
                        compute_start = dma_done;
                        dma_cursor = compute_start + tile_compute;
                    }

                    uint64_t stall = (compute_start > compute_cursor)
                                         ? (compute_start - compute_cursor)
                                         : 0;
                    uint64_t compute_end = compute_start + tile_compute;

                    stats.compute_cycles += tile_compute;
                    stats.mem_stall_cycles += stall;
                    stats.active_macs += tile_macs;
                    compute_cursor = compute_end;
                }
            }
        }

        // Account for final output write-back cycles at the end of the layer
        uint64_t write_cycles = static_cast<uint64_t>(
            std::ceil(static_cast<double>(stats.dram_write_bytes) / bytes_per_cycle));
        stats.total_cycles = std::max(compute_cursor, dma_cursor) + write_cycles;

        return stats;
    }

private:
    HardwareConfig cfg_;
};

struct CliOptions {
    HardwareConfig cfg;
    LayerShape layer;
    bool sweep_sram = false;
    bool sweep_bw = false;
};

void print_usage() {
    std::cout
        << "Usage: ./systolic_sim [options]\n"
        << "  --sram-kb <N>     Total SRAM in KB (default: 256)\n"
        << "  --bw-gbps <F>     DRAM bandwidth in GB/s (default: 67.0)\n"
        << "  --freq-ghz <F>    Clock frequency in GHz (default: 1.0)\n"
        << "  --rows <N>        Systolic array rows (default: 16)\n"
        << "  --cols <N>        Systolic array cols (default: 16)\n"
        << "  --m <N>           Matrix M dimension (default: 128)\n"
        << "  --k <N>           Matrix K dimension (default: 4096)\n"
        << "  --n <N>           Matrix N dimension (default: 4096)\n"
        << "  --no-db           Disable double-buffering overlap\n"
        << "  --sweep-sram      Sweep SRAM from 64 KB to 2048 KB\n"
        << "  --sweep-bw        Sweep bandwidth from 16 GB/s to 256 GB/s\n";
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
        } else if (arg == "--sram-kb") {
            const char* v = need_val("--sram-kb");
            if (!v) return false;
            opts.cfg.sram_bytes = static_cast<size_t>(std::strtoull(v, nullptr, 10)) * 1024ULL;
        } else if (arg == "--bw-gbps") {
            const char* v = need_val("--bw-gbps");
            if (!v) return false;
            opts.cfg.dram_bw_gbps = std::strtod(v, nullptr);
        } else if (arg == "--freq-ghz") {
            const char* v = need_val("--freq-ghz");
            if (!v) return false;
            opts.cfg.freq_ghz = std::strtod(v, nullptr);
        } else if (arg == "--rows") {
            const char* v = need_val("--rows");
            if (!v) return false;
            opts.cfg.array_rows = std::max(1, std::atoi(v));
        } else if (arg == "--cols") {
            const char* v = need_val("--cols");
            if (!v) return false;
            opts.cfg.array_cols = std::max(1, std::atoi(v));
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
        } else if (arg == "--sweep-sram") {
            opts.sweep_sram = true;
        } else if (arg == "--sweep-bw") {
            opts.sweep_bw = true;
        } else {
            std::cerr << "Unknown flag: " << arg << "\n";
            print_usage();
            return false;
        }
    }
    return true;
}

void print_row(const std::string& label, const HardwareConfig& cfg, const LayerShape& layer, const SimStats& s) {
    double peak_macs = static_cast<double>(s.total_cycles) * cfg.array_rows * cfg.array_cols;
    double util = (peak_macs > 0.0) ? (100.0 * static_cast<double>(s.active_macs) / peak_macs) : 0.0;
    uint64_t total_bytes = std::max<uint64_t>(1ULL, s.dram_read_bytes + s.dram_write_bytes);
    double ai = static_cast<double>(2ULL * s.active_macs) / static_cast<double>(total_bytes);

    std::cout << std::left << std::setw(18) << label
              << " | Cycles: " << std::right << std::setw(9) << s.total_cycles
              << " | Stalls: " << std::setw(9) << s.mem_stall_cycles
              << " | Util: " << std::setw(6) << std::fixed << std::setprecision(2) << util << "%"
              << " | AI: " << std::setw(6) << std::setprecision(2) << ai << " FLOP/B\n";
    (void)layer;
}

int main(int argc, char** argv) {
    CliOptions opts;
    if (!parse_args(argc, argv, opts)) {
        return 1;
    }

    if (opts.sweep_sram) {
        std::cout << "Sweeping SRAM for M=" << opts.layer.M << ", K=" << opts.layer.K
                  << ", N=" << opts.layer.N << ", BW=" << opts.cfg.dram_bw_gbps << " GB/s\n";
        for (size_t kb = 64; kb <= 2048; kb *= 2) {
            HardwareConfig c = opts.cfg;
            c.sram_bytes = kb * 1024ULL;
            SystolicSimulator sim(c);
            SimStats s = sim.run(opts.layer);
            print_row(std::to_string(kb) + " KB", c, opts.layer, s);
        }
        std::cout << "\n";
    }

    if (opts.sweep_bw) {
        std::cout << "Sweeping DRAM BW for M=" << opts.layer.M << ", K=" << opts.layer.K
                  << ", N=" << opts.layer.N << ", SRAM=" << (opts.cfg.sram_bytes / 1024) << " KB\n";
        for (double bw : {16.0, 32.0, 67.0, 128.0, 256.0}) {
            HardwareConfig c = opts.cfg;
            c.dram_bw_gbps = bw;
            SystolicSimulator sim(c);
            SimStats s = sim.run(opts.layer);
            print_row(std::to_string(static_cast<int>(bw)) + " GB/s", c, opts.layer, s);
        }
        std::cout << "\n";
    }

    if (!opts.sweep_sram && !opts.sweep_bw) {
        SystolicSimulator sim(opts.cfg);
        SimStats s = sim.run(opts.layer);
        print_row("Single Run", opts.cfg, opts.layer, s);
    }

    return 0;
}