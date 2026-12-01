#pragma once
#include <unordered_map>

#include "common.hpp"

// Read access to a symmetric LD matrix by rows, by tails (the values right of the diagonal) and by single value.
class LDMatrix {
public:
    virtual ~LDMatrix() {}
    virtual size_t size() const = 0;
    // Writes row i into out[j] for every j other than i.
    virtual void row(size_t i, double* out) const = 0;
    // Writes rows a to b-1 into out[(i-a)*M + j].
    virtual void rows(size_t a, size_t b, double* out) const { for (size_t i = a; i < b; i++) row(i, out + (i - a) * size()); }
    // Writes r(x, y) for every y above x into out[y-x-1].
    virtual void tail(size_t x, double* out) const = 0;
    // Writes the tails of x = a to b-1 into out[(x-a)*M + y-x-1].
    virtual void tails(size_t a, size_t b, double* out) const { for (size_t x = a; x < b; x++) tail(x, out + (x - a) * size()); }
    // Returns r(x, y) for x below y.
    virtual double value(size_t x, size_t y) const = 0;
};

// The full M x M matrix in memory.
class FullMatrix : public LDMatrix {
public:
    vector<double> R; size_t M;
    explicit FullMatrix(size_t m) : R(m * m, 0.0), M(m) {}
    size_t size() const override { return M; }
    void row(size_t i, double* out) const override { memcpy(out, &R[i * M], M * sizeof(double)); }
    void tail(size_t x, double* out) const override { if (x + 1 < M) memcpy(out, &R[x * M + x + 1], (M - x - 1) * sizeof(double)); }
    double value(size_t x, size_t y) const override { return R[x * M + y]; }
};

// The upper triangle in zero-filled mapped memory, column by column: r(x, y) for x below y is at y(y-1)/2 + x.
class PackedTri : public LDMatrix {
public:
    double* T = nullptr; size_t M = 0, bytes = 0;
    explicit PackedTri(size_t m);
    ~PackedTri();
    PackedTri(const PackedTri&) = delete;
    PackedTri& operator=(const PackedTri&) = delete;
    static size_t off(size_t y) { return y * (y - 1) / 2; }
    double& at(size_t x, size_t y) { return T[off(y) + x]; }
    size_t size() const override { return M; }
    void row(size_t i, double* out) const override {
        if (i) memcpy(out, T + off(i), i * sizeof(double));
        for (size_t j = i + 1; j < M; j++) out[j] = T[off(j) + i];
    }
    void rows(size_t a, size_t b, double* out) const override {
        for (size_t i = a; i < b; i++) if (i) memcpy(out + (i - a) * M, T + off(i), i * sizeof(double));
        // Right of the diagonal the values come from the later columns, copied in 64 x 64 tiles.
        for (size_t j0 = a + 1; j0 < M; j0 += 64) {
            const size_t j1 = std::min(M, j0 + 64);
            for (size_t i0 = a; i0 < b; i0 += 64) {
                const size_t i1 = std::min(b, i0 + 64);
                for (size_t j = j0; j < j1; j++) {
                    const size_t ie = std::min(i1, j);
                    const double* c = T + off(j);
                    for (size_t i = i0; i < ie; i++) out[(i - a) * M + j] = c[i];
                }
            }
        }
    }
    void tail(size_t x, double* out) const override { for (size_t y = x + 1; y < M; y++) out[y - x - 1] = T[off(y) + x]; }
    double value(size_t x, size_t y) const override { return T[off(y) + x]; }
    void tails(size_t a, size_t b, double* out) const override {
        for (size_t y0 = a + 1; y0 < M; y0 += 64) {
            const size_t y1 = std::min(M, y0 + 64);
            for (size_t x0 = a; x0 < b; x0 += 64) {
                const size_t x1 = std::min(b, x0 + 64);
                for (size_t y = y0; y < y1; y++) {
                    const size_t xe = std::min(x1, y);
                    const double* c = T + off(y);
                    for (size_t x = x0; x < xe; x++) out[(x - a) * M + (y - x - 1)] = c[x];
                }
            }
        }
    }
};

// The same triangle in an unlinked temporary file for --memory runs, with a read-ahead buffer for the writers.
class FileTri : public LDMatrix {
public:
    int fd = -1; size_t M = 0;
    size_t ahead = 0;
    FileTri(size_t m, const string& dir);
    ~FileTri();
    FileTri(const FileTri&) = delete;
    FileTri& operator=(const FileTri&) = delete;
    static size_t off(size_t y) { return y * (y - 1) / 2; }
    void put(size_t y, size_t x0, const double* v, size_t cnt);
    void get(size_t y, size_t x0, double* v, size_t cnt) const;
    size_t size() const override { return M; }
    void row(size_t i, double* out) const override;
    void rows(size_t a, size_t b, double* out) const override;
    void tail(size_t x, double* out) const override;
    void tails(size_t a, size_t b, double* out) const override;
    double value(size_t x, size_t y) const override { double v; get(y, x, &v, 1); return v; }
private:
    mutable vector<double> ra;
    mutable vector<size_t> ra_off;
    mutable size_t ra_a = 0, ra_b = 0;
    void fill(size_t a, size_t b) const;
};

// Wraps a matrix that leaves out the SNPs copying an earlier SNP, and returns a copy's values from its original's.
class DupLD : public LDMatrix {
public:
    DupLD(std::unique_ptr<LDMatrix> in, vector<int32_t> rep, vector<int8_t> sg, const vector<SnpStats>& st, size_t n,
          int nt, size_t keep_bytes);
    size_t size() const override { return M; }
    void row(size_t i, double* out) const override;
    void rows(size_t a, size_t b, double* out) const override;
    void tail(size_t x, double* out) const override;
    void tails(size_t a, size_t b, double* out) const override;
    double value(size_t x, size_t y) const override;
private:
    std::unique_ptr<LDMatrix> in;
    vector<int32_t> rep;
    vector<int8_t> sg;
    const vector<SnpStats>& st;
    size_t M, n; int nt; size_t cap;
    vector<uint32_t> dups;
    vector<int32_t> grp;
    vector<vector<uint32_t>> gmem;
    struct Kept { size_t first; vector<double> v; };
    mutable std::unordered_map<size_t, Kept> kept;
    mutable size_t kept_bytes = 0, next_a = 0;
    mutable int kept_mode = 0;
    size_t rep_of(size_t x) const { return rep[x] < 0 ? x : size_t(rep[x]); }
    size_t last_copy(size_t p) const { return gmem[grp[p]].back(); }
    double same(size_t u, size_t v) const;
    void fix_row(size_t i, double* row) const;
    void copy_row(size_t i, const double* rp, double* out) const;
    double lower(size_t q, size_t x, size_t a, const double* blk, bool use_kept) const;
    void fix_tail(size_t x, double* tl, size_t a, const double* blk, bool use_kept) const;
    void copy_tail(size_t x, const double* tp, size_t first, double* tl) const;
    void start(int mode, size_t a) const;
    void keep(size_t a, size_t b, const double* blk) const;
};

int bcor_bytes(const string& c, uint8_t& code);
void check_output(const string& fn);
void write_text(const string& fn, const LDMatrix& R, const vector<SnpStats>& st, int nt, int precision);
void write_bcor(const string& fn, const LDMatrix& R, const vector<Snp>& snps, const vector<SnpStats>& st,
                uint32_t n_samples, const string& comp, int nt);
char* fmt_g(char* p, char* end, double v);
void write_freq(const string& fn, const vector<Snp>& snps, const vector<SnpStats>& st, size_t n_samples);
