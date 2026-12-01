// Declarations shared by all source files.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#define FASTLD_VERSION "1.3.1"

using std::string;
using std::vector;
using Clock = std::chrono::steady_clock;

[[noreturn]] void die(const string& m);
// Name of the output file being written, which die() removes.
extern string g_partial_output;
void info(const char* k, const string& v);
void warn(const string& m);
inline double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
vector<string> split(const string& s, const string& delims, bool skip_empty);
string trim_cr(string s);

// Command-line options.
struct Opts {
    string in_files, compression = "medium", dataset, format;
    bool write_text = false, write_bcor = false, stats = false;
    bool write_freq = false;
    int n_threads = 1;
    int precision = 6;
    double sample_miss = 0.1;
    double memory_gb = 0;
    size_t chunk = 0;
    bool force_double = false;
    string tmp_dir;
};

// One SNP of the Z file and where its genotypes are: a BGEN block (off, size) or a PLINK variant's index (off).
struct Snp {
    string rsid, chrom, a1, a2;
    uint32_t pos = 0;
    int64_t off = -1, size = 0;
    bool flip = false;
};

// One decoded SNP: per sample the dosage of Z allele2 times den (0 where missing),
// the missing flags, and the exact sums over the observed samples.
struct Var {
    vector<int32_t> k;
    vector<uint8_t> miss;
    vector<uint32_t> miss_idx;
    uint32_t den = 0, n_miss = 0;
    uint8_t bits = 0;
    int64_t sx = 0, sxx = 0;
    bool hard = false;
    uint32_t hard_d = 0;
    uint32_t c0 = 0, c2 = 0;
    bool sums_done = false;
    double pv = 0;
    bool pv_known = false;
};

// Sums and flags of one SNP, kept for the whole run.
struct SnpStats {
    double mean = 0, inv_sd = 0;
    int64_t sx = 0, sxx = 0;
    uint32_t n_miss = 0, den = 0, hard_d = 0;
    uint32_t nnz = 0;
    uint8_t bits = 0;
    bool na = false, mono = false, hard = false;
    bool flip = false;
    double pv = 0;
    bool pv_known = false;
};

// A genotype file with the Z-file SNPs matched and the samples selected,
// decoded by several threads that each hold their own context.
struct ThreadCtx;
class Source {
public:
    virtual ~Source() {}
    virtual size_t n_samples() const = 0;
    virtual size_t n_file_samples() const = 0;
    virtual std::unique_ptr<ThreadCtx, void (*)(ThreadCtx*)> make_ctx() const = 0;
    virtual void decode(size_t j, Var& v, ThreadCtx* ctx) const = 0;
    // Decodes only the numerators v.k, for a SNP whose statistics are already known.
    virtual void decode_k(size_t j, Var& v, ThreadCtx* ctx) const { decode(j, v, ctx); }
    // Decodes like decode() with the plain one-sample-at-a-time loop, the reference of the spot check.
    virtual void decode_plain(size_t j, Var& v, ThreadCtx* ctx) const { decode(j, v, ctx); }
    virtual string describe() const = 0;
};

void finish_var(Var& v);

std::unique_ptr<Source> open_bgen(const std::map<string, string>& col, const string& master, int line,
                                  vector<Snp>& snps, size_t n_samples_expected);
std::unique_ptr<Source> open_plink(const std::map<string, string>& col, const string& master, int line,
                                   vector<Snp>& snps, size_t n_samples_expected, const string& fmt);

const char* bgen_decoder_name();

vector<Snp> read_z(const string& fn);
vector<string> read_id_file_first_col(const string& fn, int skip_lines);
