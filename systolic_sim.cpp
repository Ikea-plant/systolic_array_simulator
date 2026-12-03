#include "systolic_sim.hpp"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

struct CliOptions {
    HardwareConfig cfg;
    LayerShape layer;
    bool compare_dataflows = false;
    bool csv = false;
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
        << "  --no-db              Disable double-buffering overlap\n"
        << "  --csv                Output metrics as CSV (with header)\n";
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
        } else if (arg == "--csv") {
            opts.csv = true;
        } else {
            std::cerr << "Unknown flag: " << arg << "\n";
            print_usage();
            return false;
        }
    }
    return true;
}

void print_csv_header() {
    std::cout
        << "dataflow,M,K,N,sram_kb,dram_bw_gbps,sram_bw_gbps,freq_ghz,double_buffer,"
        << "total_cycles,compute_cycles,dram_stall_cycles,sram_psum_stall_cycles,"
        << "sram_psum_transfer_cycles,mac_util_pct,arithmetic_intensity,ridge_point,"
        << "peak_gflops,roofline_attainable_gflops,achieved_gflops,bound,"
        << "psum_stationary_pe_steps,psum_sram_writes,psum_sram_reads,"
        << "psum_sram_write_bytes,psum_sram_read_bytes\n";
}

void print_csv_row(const HardwareConfig& cfg, const LayerShape& layer, const SimStats& s) {
    const RooflineMetrics rm = compute_roofline(cfg, s);
    const double peak_macs = static_cast<double>(s.total_cycles) * cfg.array_rows * cfg.array_cols;
    const double util =
        (peak_macs > 0.0) ? (100.0 * static_cast<double>(s.active_macs) / peak_macs) : 0.0;

    std::cout << to_short_tag(cfg.dataflow) << ","
              << layer.M << "," << layer.K << "," << layer.N << ","
              << (cfg.sram_bytes / 1024) << ","
              << cfg.dram_bw_gbps << "," << cfg.sram_bw_gbps << "," << cfg.freq_ghz << ","
              << (cfg.double_buffer ? 1 : 0) << ","
              << s.total_cycles << "," << s.compute_cycles << ","
              << s.dram_stall_cycles << "," << s.sram_psum_stall_cycles << ","
              << s.sram_psum_transfer_cycles << ","
              << std::fixed << std::setprecision(4) << util << ","
              << rm.arithmetic_intensity << "," << rm.ridge_point << ","
              << rm.peak_gflops << "," << rm.roofline_attainable_gflops << ","
              << rm.achieved_gflops << "," << rm.bound << ","
              << s.psum_stationary_pe_steps << "," << s.psum_sram_writes << ","
              << s.psum_sram_reads << "," << s.psum_sram_write_bytes << ","
              << s.psum_sram_read_bytes << "\n";
}

void print_report(const HardwareConfig& cfg, const LayerShape& layer, const SimStats& s) {
    const RooflineMetrics rm = compute_roofline(cfg, s);
    const double peak_macs = static_cast<double>(s.total_cycles) * cfg.array_rows * cfg.array_cols;
    const double util =
        (peak_macs > 0.0) ? (100.0 * static_cast<double>(s.active_macs) / peak_macs) : 0.0;

    std::cout << "=== " << to_string(cfg.dataflow)
              << " | Layer (" << layer.M << "x" << layer.K << "x" << layer.N << ") ===\n"
              << "  Total cycles             : " << s.total_cycles << "\n"
              << "  Compute cycles           : " << s.compute_cycles << "\n"
              << "  DRAM stall cycles        : " << s.dram_stall_cycles << "\n"
              << "  SRAM PSUM xfer cycles    : " << s.sram_psum_transfer_cycles << "\n"
              << "  SRAM PSUM stall cycles   : " << s.sram_psum_stall_cycles << "\n"
              << "  MAC utilization          : " << std::fixed << std::setprecision(2) << util << "%\n"
              << "  Arithmetic Intensity     : " << rm.arithmetic_intensity << " FLOPs/Byte\n"
              << "  Roofline Ridge Point     : " << rm.ridge_point << " FLOPs/Byte\n"
              << "  Roofline Bound           : " << rm.bound << "\n"
              << "  Achieved / Attainable    : " << rm.achieved_gflops << " / "
              << rm.roofline_attainable_gflops << " GFLOP/s (Peak: " << rm.peak_gflops << ")\n"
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

    if (opts.csv) {
        print_csv_header();
    }

    if (opts.compare_dataflows) {
        for (DataflowMode mode : {DataflowMode::WeightStationary, DataflowMode::OutputStationary}) {
            HardwareConfig c = opts.cfg;
            c.dataflow = mode;
            SystolicSimulator sim(c);
            SimStats s = sim.run(opts.layer);
            if (opts.csv) {
                print_csv_row(c, opts.layer, s);
            } else {
                print_report(c, opts.layer, s);
            }
        }
    } else {
        SystolicSimulator sim(opts.cfg);
        SimStats s = sim.run(opts.layer);
        if (opts.csv) {
            print_csv_row(opts.cfg, opts.layer, s);
        } else {
            print_report(opts.cfg, opts.layer, s);
        }
    }

    return 0;
}