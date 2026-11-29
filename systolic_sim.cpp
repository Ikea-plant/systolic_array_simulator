#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

struct HardwareConfig {
    int array_rows = 16;             // R
    int array_cols = 16;             // C
    double freq_ghz = 1.0;           // Clock frequency in GHz (1 cycle = 1 ns at 1 GHz)
    double dram_bw_gbps = 67.0;      // Off-chip bandwidth in GB/s (e.g., ~67 GB/s on M1)
    size_t sram_bytes = 256 * 1024;  // On-chip scratchpad size in bytes
    size_t elem_bytes = 2;           // FP16 / BF16 = 2 bytes per element
};

struct LayerShape {
    int M;  // Output rows (tokens / batch * seq)
    int K;  // Inner reduction dimension (hidden_dim)
    int N;  // Output cols (projection / ffn_dim)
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

        // Bytes per clock cycle: (GB/s) / (GHz) == bytes / cycle
        const double bytes_per_cycle = cfg_.dram_bw_gbps / cfg_.freq_ghz;

        // Choose tile sizes aligned to systolic array dimensions
        const int tm = std::min(layer.M, cfg_.array_rows * 4);
        const int tn = std::min(layer.N, cfg_.array_cols * 4);

        // Pick tk so A_tile (tm*tk) + B_tile (tk*tn) + C_tile (tm*tn) fits in SRAM
        const size_t c_tile_bytes = static_cast<size_t>(tm) * tn * cfg_.elem_bytes;
        const size_t per_k_bytes = static_cast<size_t>(tm + tn) * cfg_.elem_bytes;
        int tk = 1;
        if (cfg_.sram_bytes > c_tile_bytes + per_k_bytes && per_k_bytes > 0) {
            size_t budget_for_k = cfg_.sram_bytes - c_tile_bytes;
            tk = static_cast<int>(std::max<size_t>(1, budget_for_k / per_k_bytes));
            tk = std::min(tk, layer.K);
        }

        const int num_m_tiles = (layer.M + tm - 1) / tm;
        const int num_n_tiles = (layer.N + tn - 1) / tn;
        const int num_k_tiles = (layer.K + tk - 1) / tk;

        for (int mi = 0; mi < num_m_tiles; ++mi) {
            int cur_m = std::min(tm, layer.M - mi * tm);
            for (int ni = 0; ni < num_n_tiles; ++ni) {
                int cur_n = std::min(tn, layer.N - ni * tn);

                // Load initial output tile if accumulating across K, then store final C tile
                uint64_t c_bytes = static_cast<uint64_t>(cur_m) * cur_n * cfg_.elem_bytes;
                stats.dram_write_bytes += c_bytes;

                for (int ki = 0; ki < num_k_tiles; ++ki) {
                    int cur_k = std::min(tk, layer.K - ki * tk);

                    uint64_t a_bytes = static_cast<uint64_t>(cur_m) * cur_k * cfg_.elem_bytes;
                    uint64_t b_bytes = static_cast<uint64_t>(cur_k) * cur_n * cfg_.elem_bytes;
                    stats.dram_read_bytes += (a_bytes + b_bytes);

                    // Weight-stationary passes across array_cols width
                    int n_passes = (cur_n + cfg_.array_cols - 1) / cfg_.array_cols;
                    int m_passes = (cur_m + cfg_.array_rows - 1) / cfg_.array_rows;
                    int fill_drain = cfg_.array_rows + cfg_.array_cols;

                    uint64_t tile_compute_cycles =
                        static_cast<uint64_t>(m_passes) * n_passes * cur_k + fill_drain;

                    uint64_t tile_macs =
                        static_cast<uint64_t>(cur_m) * cur_k * cur_n;

                    uint64_t tile_mem_cycles = static_cast<uint64_t>(
                        std::ceil(static_cast<double>(a_bytes + b_bytes) / bytes_per_cycle));

                    // Simple non-overlapped / partially stalled model to expose bandwidth limits
                    uint64_t stall = (tile_mem_cycles > tile_compute_cycles)
                                         ? (tile_mem_cycles - tile_compute_cycles)
                                         : 0;

                    stats.compute_cycles += tile_compute_cycles;
                    stats.mem_stall_cycles += stall;
                    stats.active_macs += tile_macs;
                    stats.total_cycles += (tile_compute_cycles + stall);
                }
            }
        }

        return stats;
    }

private:
    HardwareConfig cfg_;
};

int main() {
    HardwareConfig cfg;
    SystolicSimulator sim(cfg);

    std::vector<LayerShape> layers = {
        {1, 4096, 4096},     // Decode-like batch=1 linear projection (memory-bound)
        {128, 4096, 4096},   // Prefill/batched linear projection (more compute-heavy)
        {512, 4096, 11008}   // Larger FFN projection
    };

    for (const auto& layer : layers) {
        SimStats s = sim.run(layer);
        double peak_mac_capacity =
            static_cast<double>(s.total_cycles) * cfg.array_rows * cfg.array_cols;
        double mac_util = (peak_mac_capacity > 0.0)
                              ? (100.0 * static_cast<double>(s.active_macs) / peak_mac_capacity)
                              : 0.0;
        double ai = static_cast<double>(2ULL * s.active_macs) /
                    static_cast<double>(std::max<uint64_t>(1ULL, s.dram_read_bytes + s.dram_write_bytes));

        std::cout << "Layer (" << layer.M << "x" << layer.K << "x" << layer.N << ")\n"
                  << "  Total cycles     : " << s.total_cycles << "\n"
                  << "  Compute cycles   : " << s.compute_cycles << "\n"
                  << "  Mem stall cycles : " << s.mem_stall_cycles << "\n"
                  << "  MAC utilization  : " << std::fixed << std::setprecision(2) << mac_util << "%\n"
                  << "  Arithmetic Int.  : " << std::setprecision(2) << ai << " FLOPs/Byte\n\n";
    }
    return 0;
}