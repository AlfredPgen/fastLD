// Matrix storage, the wrapper for copies, and the text, BCOR and frequency writers.
#include <charconv>

#include <libdeflate.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>

#include "output.hpp"

namespace {
// Writes NAME.tmp and renames it to NAME when complete, so that NAME is never a partial file.
struct OutFile {
    string fn, tmp;
    FILE* f = nullptr;
    explicit OutFile(const string& name) : fn(name), tmp(name + ".tmp") {
        struct stat sb;
        const bool special = lstat(fn.c_str(), &sb) == 0 && !S_ISREG(sb.st_mode);
        if (special || !(f = fopen(tmp.c_str(), "wb"))) { tmp = fn; f = fopen(fn.c_str(), "wb"); }
        if (!f) die("cannot write '" + fn + "'");
        if (tmp != fn) g_partial_output = tmp;
    }
    void write(const void* p, size_t n) { if (n && fwrite(p, 1, n, f) != n) die("write error on '" + fn + "' (disk full?)"); }
    void done() {
        const bool failed = ferror(f) != 0;
        if (fclose(f) != 0 || failed) die("write error on '" + fn + "' (disk full?)");
        f = nullptr;
        if (tmp != fn && rename(tmp.c_str(), fn.c_str()) != 0) die("cannot rename '" + tmp + "' to '" + fn + "'");
        g_partial_output.clear();
    }
};
}

// Stops the run before any computation when an output file cannot be created.
void check_output(const string& fn) {
    struct stat sb;
    const bool exists = lstat(fn.c_str(), &sb) == 0;
    if (exists && S_ISDIR(sb.st_mode)) die("cannot write '" + fn + "': it is a directory");
    if (exists && !S_ISREG(sb.st_mode)) return;
    const string tmp = fn + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "wb")) { fclose(f); unlink(tmp.c_str()); return; }
    FILE* f = fopen(fn.c_str(), "ab");
    if (!f) die("cannot write '" + fn + "'");
    fclose(f);
    if (!exists) unlink(fn.c_str());
}

PackedTri::PackedTri(size_t m) : M(m) {
    bytes = std::max<size_t>(m > 1 ? m * (m - 1) / 2 * sizeof(double) : 0, 4096);
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) die("out of memory allocating the LD matrix (" + std::to_string(bytes >> 20) + " MB)");
    if (getenv("FASTLD_TRI_THP")) madvise(p, bytes, MADV_HUGEPAGE);
    T = (double*)p;
}
PackedTri::~PackedTri() { if (T) munmap(T, bytes); }

// Creates the temporary file at its full size and unlinks it, so that it disappears when closed.
FileTri::FileTri(size_t m, const string& dir) : M(m) {
    string tmpl = (dir.empty() ? string(".") : dir) + "/.fastLD-ld-XXXXXX";
    vector<char> name(tmpl.begin(), tmpl.end()); name.push_back(0);
    fd = mkstemp(name.data());
    if (fd < 0) die("--memory: cannot create a temporary file in '" + dir + "' for the LD matrix");
    unlink(name.data());
    const off_t bytes = off_t(m > 1 ? m * (m - 1) / 2 : 0) * off_t(sizeof(double));
    if (bytes && ftruncate(fd, bytes) != 0) die("--memory: cannot size the temporary LD file (disk full?)");
}
FileTri::~FileTri() { if (fd >= 0) close(fd); }
// Reads or writes exactly n bytes at an offset or stops the run.
static void pio(bool wr, int fd, void* p, size_t n, off_t off) {
    char* c = (char*)p;
    while (n) {
        ssize_t r = wr ? pwrite(fd, c, n, off) : pread(fd, c, n, off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die(wr ? "--memory: write error on the temporary LD file (disk full?)" : "--memory: read error on the temporary LD file");
        c += r; n -= r; off += r;
    }
}
void FileTri::put(size_t y, size_t x0, const double* v, size_t cnt) { pio(true, fd, (void*)v, cnt * sizeof(double), off_t(off(y) + x0) * 8); }
void FileTri::get(size_t y, size_t x0, double* v, size_t cnt) const { pio(false, fd, v, cnt * sizeof(double), off_t(off(y) + x0) * 8); }
// Reads rows a to b-1 of every later column into the read-ahead buffer, one read per column.
void FileTri::fill(size_t a, size_t b) const {
    ra_a = a; ra_b = b;
    ra_off.resize(M - a);
    size_t tot = 0;
    for (size_t y = a + 1; y < M; y++) { ra_off[y - a - 1] = tot; tot += std::min(b, y) - a; }
    ra.resize(tot);
    for (size_t y = a + 1; y < M; y++) get(y, a, &ra[ra_off[y - a - 1]], std::min(b, y) - a);
}
void FileTri::rows(size_t a, size_t b, double* out) const {
    for (size_t i = a; i < b; i++) if (i) get(i, 0, out + (i - a) * M, i);
    if (a < ra_a || b > ra_b || ra_off.empty()) fill(a, std::min(M, std::max(b, a + ahead)));
    for (size_t j = a + 1; j < M; j++) {
        const size_t ie = std::min(b, j), base = ra_off[j - ra_a - 1] - ra_a;
        for (size_t i = a; i < ie; i++) out[(i - a) * M + j] = ra[base + i];
    }
}
void FileTri::tails(size_t a, size_t b, double* out) const {
    if (a < ra_a || b > ra_b || ra_off.empty()) fill(a, std::min(M, std::max(b, a + ahead)));
    for (size_t y = a + 1; y < M; y++) {
        const size_t xe = std::min(b, y), base = ra_off[y - ra_a - 1] - ra_a;
        for (size_t x = a; x < xe; x++) out[(x - a) * M + (y - x - 1)] = ra[base + x];
    }
}
void FileTri::row(size_t i, double* out) const {
    if (i) get(i, 0, out, i);
    for (size_t j = i + 1; j < M; j++) get(j, i, out + j, 1);
}
void FileTri::tail(size_t x, double* out) const { for (size_t y = x + 1; y < M; y++) get(y, x, out + (y - x - 1), 1); }

// Applies a copy's sign as 0 - r, which keeps a zero positive as the engine gives it.
static inline double sgm(int s, double r) { return s > 0 ? r : 0.0 - r; }

// Checks the copy map and lists each original's copies.
DupLD::DupLD(std::unique_ptr<LDMatrix> in_, vector<int32_t> rep_, vector<int8_t> sg_, const vector<SnpStats>& st_, size_t n_,
             int nt_, size_t keep_bytes)
    : in(std::move(in_)), rep(std::move(rep_)), sg(std::move(sg_)), st(st_), M(in->size()), n(n_), nt(nt_), cap(keep_bytes) {
    if (rep.size() != M || sg.size() != M) die("internal: copy map size");
    grp.assign(M, -1);
    for (size_t d = 0; d < M; d++) {
        if (rep[d] < 0) continue;
        const size_t p = size_t(rep[d]);
        if (p >= d || rep[p] >= 0 || sg[p] != 1) die("internal: copy map");
        dups.push_back((uint32_t)d);
        if (grp[p] < 0) { grp[p] = (int32_t)gmem.size(); gmem.emplace_back(); }
        gmem[grp[p]].push_back((uint32_t)d);
    }
}

// r between two SNPs of one group, from the original's exact sums by the engine's formula.
double DupLD::same(size_t u, size_t v) const {
    const SnpStats &P = st[rep_of(u)], &a = st[u], &b = st[v];
    const __int128 nn = (__int128)n, two = 2 * (__int128)P.den;
    const int su = sg[u], sv = sg[v];
    const __int128 cu = su > 0 ? 0 : two, cv = sv > 0 ? 0 : two;
    const __int128 C = nn * cu * cv + (cu * sv + cv * su) * (__int128)P.sx + (__int128)(su * sv) * P.sxx;
    const __int128 num = nn * C - (__int128)a.sx * b.sx;
    return double(num) / sqrt(double(nn * a.sxx - (__int128)a.sx * a.sx) * double(nn * b.sxx - (__int128)b.sx * b.sx));
}

// Fills the copies' columns in the row of a SNP that is not a copy.
void DupLD::fix_row(size_t i, double* row) const {
    for (uint32_t d : dups) { const size_t q = size_t(rep[d]); row[d] = q == i ? same(i, d) : sgm(sg[d], row[q]); }
}
// Builds the row of copy i from its original's filled row.
void DupLD::copy_row(size_t i, const double* rp, double* out) const {
    const size_t p = size_t(rep[i]); const int s = sg[i];
    for (size_t j = 0; j < M; j++) out[j] = sgm(s, rp[j]);
    out[p] = same(i, p);
    for (uint32_t d : gmem[grp[p]]) if (d != i) out[d] = same(i, d);
}

// Clears the kept rows unless this block continues the previous one in the same mode.
void DupLD::start(int mode, size_t a) const {
    if (a == 0 || a != next_a || mode != kept_mode) { kept.clear(); kept_bytes = 0; }
    kept_mode = mode;
}
// Drops the kept rows whose copies are done and keeps the rows of
// originals with copies in later blocks, up to the byte cap.
void DupLD::keep(size_t a, size_t b, const double* blk) const {
    for (auto it = kept.begin(); it != kept.end();) {
        if (last_copy(it->first) < b) { kept_bytes -= it->second.v.size() * sizeof(double); it = kept.erase(it); }
        else ++it;
    }
    for (size_t p = a; p < b; p++) {
        if (grp[p] < 0 || last_copy(p) < b) continue;
        const size_t first = kept_mode == 1 ? 0 : b, cnt = M - first;
        if (kept_bytes + cnt * sizeof(double) > cap) continue;
        const double* s = kept_mode == 1 ? blk + (p - a) * M : blk + (p - a) * M + (b - p - 1);
        kept[p] = Kept{first, vector<double>(s, s + cnt)};
        kept_bytes += cnt * sizeof(double);
    }
    next_a = b;
}

void DupLD::rows(size_t a, size_t b, double* out) const {
    start(1, a);
    in->rows(a, b, out);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
    for (size_t i = a; i < b; i++) if (rep[i] < 0) fix_row(i, out + (i - a) * M);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (size_t i = a; i < b; i++) {
        if (rep[i] < 0) continue;
        const size_t p = size_t(rep[i]);
        vector<double> tmp;
        const double* rp;
        const auto it = p < a ? kept.find(p) : kept.end();
        if (p >= a) rp = out + (p - a) * M;
        else if (it != kept.end()) rp = it->second.v.data();
        else { tmp.resize(M); in->row(p, tmp.data()); fix_row(p, tmp.data()); rp = tmp.data(); }
        copy_row(i, rp, out + (i - a) * M);
    }
    keep(a, b, out);
}
void DupLD::row(size_t i, double* out) const {
    if (rep[i] < 0) { in->row(i, out); fix_row(i, out); return; }
    vector<double> tmp(M);
    in->row(size_t(rep[i]), tmp.data()); fix_row(size_t(rep[i]), tmp.data());
    copy_row(i, tmp.data(), out);
}

// Returns r(q, x) for q below x from this block's tails, a kept tail or the inner matrix.
double DupLD::lower(size_t q, size_t x, size_t a, const double* blk, bool use_kept) const {
    if (blk && q >= a) return blk[(q - a) * M + (x - q - 1)];
    if (use_kept && kept_mode == 2) {
        const auto it = kept.find(q);
        if (it != kept.end() && x >= it->second.first) return it->second.v[x - it->second.first];
    }
    return in->value(q, x);
}
// Fills the copies' entries in the tail of a SNP that is not a copy.
void DupLD::fix_tail(size_t x, double* tl, size_t a, const double* blk, bool use_kept) const {
    for (auto it = std::upper_bound(dups.begin(), dups.end(), (uint32_t)x); it != dups.end(); ++it) {
        const size_t d = *it, q = size_t(rep[d]);
        tl[d - x - 1] = q == x ? same(x, d) : sgm(sg[d], q > x ? tl[q - x - 1] : lower(q, x, a, blk, use_kept));
    }
}
// Builds the tail of copy x from its original's filled tail.
void DupLD::copy_tail(size_t x, const double* tp, size_t first, double* tl) const {
    const size_t p = size_t(rep[x]); const int s = sg[x];
    for (size_t y = x + 1; y < M; y++) tl[y - x - 1] = sgm(s, tp[y - first]);
    for (uint32_t d : gmem[grp[p]]) if (d > x) tl[d - x - 1] = same(x, d);
}

void DupLD::tails(size_t a, size_t b, double* out) const {
    start(2, a);
    in->tails(a, b, out);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
    for (size_t x = a; x < b; x++) if (rep[x] < 0) fix_tail(x, out + (x - a) * M, a, out, true);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (size_t x = a; x < b; x++) {
        if (rep[x] < 0) continue;
        const size_t p = size_t(rep[x]);
        vector<double> tmp;
        const double* tp; size_t first;
        const auto it = p < a ? kept.find(p) : kept.end();
        if (p >= a) { tp = out + (p - a) * M; first = p + 1; }
        else if (it != kept.end()) { tp = it->second.v.data(); first = it->second.first; }
        else { tmp.resize(M); in->tail(p, tmp.data()); fix_tail(p, tmp.data(), a, nullptr, true); tp = tmp.data(); first = p + 1; }
        copy_tail(x, tp, first, out + (x - a) * M);
    }
    keep(a, b, out);
}
void DupLD::tail(size_t x, double* out) const {
    if (rep[x] < 0) { in->tail(x, out); fix_tail(x, out, x, nullptr, false); return; }
    const size_t p = size_t(rep[x]);
    vector<double> tmp(M);
    in->tail(p, tmp.data()); fix_tail(p, tmp.data(), p, nullptr, false);
    copy_tail(x, tmp.data(), p + 1, out);
}

double DupLD::value(size_t x, size_t y) const {
    const size_t px = rep_of(x), py = rep_of(y);
    if (px == py) return same(x, y);
    return sgm(sg[x] * sg[y], in->value(std::min(px, py), std::max(px, py)));
}

// Returns the bytes per value and sets the file code of a BCOR compression level.
int bcor_bytes(const string& c, uint8_t& code) {
    if (c == "low") { code = 0; return 2; }
    if (c == "medium") { code = 1; return 4; }
    if (c == "high") { code = 2; return 8; }
    if (c == "ultra-low") { code = 3; return 1; }
    die("unknown --compression '" + c + "'");
}

// Formats like printf %g with 6 digits: a fast path for 1e-4 <= |v| <
// 1 away from rounding ties, std::to_chars otherwise.
char* fmt_g(char* p, char* end, double v) {
    double a = fabs(v);
    if (a >= 1e-4 && a < 1.0) {
        int X; double sc;
        if (a >= 0.1) { X = 1; sc = 1e6; } else if (a >= 0.01) { X = 2; sc = 1e7; } else if (a >= 0.001) { X = 3; sc = 1e8; } else { X = 4; sc = 1e9; }
        double m = a * sc, q = floor(m), f = m - q;
        if (fabs(f - 0.5) > 1e-6) {
            uint32_t dgt = uint32_t(q) + (f > 0.5);
            if (dgt >= 100000 && dgt < 1000000) {
                if (v < 0) *p++ = '-';
                *p++ = '0'; *p++ = '.';
                for (int z = 1; z < X; z++) *p++ = '0';
                char t[6];
                for (int z = 5; z >= 0; z--) { t[z] = char('0' + dgt % 10); dgt /= 10; }
                int last = 5; while (t[last] == '0') last--;
                memcpy(p, t, last + 1); return p + last + 1;
            }
        }
    }
    return std::to_chars(p, end, v, std::chars_format::general, 6).ptr;
}

// Writes each SNP's allele2 frequency, dosage variance and IMPUTE info score from the exact sums.
void write_freq(const string& fn, const vector<Snp>& snps, const vector<SnpStats>& st, size_t n_samples) {
    if (st.size() != snps.size()) die("internal: " + std::to_string(st.size()) + " SNP statistics for " + std::to_string(snps.size()) + " SNPs");
    OutFile out(fn);
    FILE* f = out.f;
    fputs("rsid allele1 allele2 allele2_freq allele2_var info\n", f);
    for (size_t j = 0; j < snps.size(); j++) {
        const SnpStats& s = st[j];
        fprintf(f, "%s %s %s ", snps[j].rsid.c_str(), snps[j].a1.c_str(), snps[j].a2.c_str());
        const size_t nobs = n_samples - std::min<size_t>(s.n_miss, n_samples);
        if (nobs == 0 || s.den == 0) { fputs("NA NA NA\n", f); continue; }
        const __int128 ssn = (__int128)nobs * s.sxx - (__int128)s.sx * s.sx;
        const double nd = double(nobs) * double(s.den);
        const double fr = double(s.sx) / (2.0 * nd);
        fprintf(f, "%.8g %.8g ", fr, double(ssn) / (nd * nd));
        const double hw = 2.0 * double(nobs) * fr * (1.0 - fr) * double(s.den) * double(s.den);
        if (!s.pv_known) fputs("NA\n", f);
        else if (!(hw > 0)) fputs("1\n", f);
        else fprintf(f, "%.6g\n", 1.0 - s.pv / hw);
    }
    out.done();
}

// Writes the matrix as text, with every row a gzip member of its own when the name ends in .gz.
void write_text(const string& fn, const LDMatrix& R, const vector<SnpStats>& st, int nt, int precision) {
    OutFile out(fn);
    const size_t M = R.size();
    const bool gz = fn.size() > 3 && fn.compare(fn.size() - 3, 3, ".gz") == 0;
    int gz_level = 6;
    if (const char* lv = getenv("FASTLD_GZIP_LEVEL")) gz_level = std::max(1, std::min(12, atoi(lv)));
    vector<libdeflate_compressor*> comp(gz ? size_t(std::max(nt, 1)) : size_t(0), nullptr);
    for (auto& c : comp) if (!(c = libdeflate_alloc_compressor(gz_level))) die("out of memory (gzip compressor)");
    vector<string> zbuf(comp.size());
    const size_t ROWS = std::max<size_t>(16, std::min<size_t>(256, (size_t(32) << 20) / (8 * std::max<size_t>(M, 1))));
    const size_t width = 8 + size_t(precision) + 8;
    vector<string> buf(std::min(ROWS, std::max<size_t>(M, 1)));
    vector<double> blk(std::min(ROWS, std::max<size_t>(M, 1)) * M);
    for (size_t a = 0; a < M; a += ROWS) {
        size_t b = std::min(M, a + ROWS);
        R.rows(a, b, blk.data());
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
        for (size_t i = a; i < b; i++) {
            const double* row = &blk[(i - a) * M];
            string& s = buf[i - a];
            s.resize(M * width + 2);
            char* p = s.data(); char* e = p + s.size();
            for (size_t j = 0; j < M; j++) {
                if (i == j) { *p++ = '1'; }
                else if (st[i].na || st[j].na) { memcpy(p, "nan", 3); p += 3; }
                else if (st[i].mono || st[j].mono) { memcpy(p, "-nan", 4); p += 4; }
                else if (precision == 6) p = fmt_g(p, e, row[j]);
                else p = std::to_chars(p, e, row[j], std::chars_format::general, precision).ptr;
                *p++ = ' ';
            }
            *p++ = '\n';
            s.resize(p - s.data());
            if (gz) {
                const size_t th = size_t(omp_get_thread_num());
                string& z = zbuf[th];
                z.resize(libdeflate_gzip_compress_bound(comp[th], s.size()));
                const size_t zn = libdeflate_gzip_compress(comp[th], s.data(), s.size(), z.data(), z.size());
                if (!zn) die("gzip compression failed for '" + fn + "'");
                s.assign(z.data(), zn);
            }
        }
        for (size_t i = a; i < b; i++) out.write(buf[i - a].data(), buf[i - a].size());
    }
    for (auto c : comp) libdeflate_free_compressor(c);
    out.done();
}

// Encodes one tail as BCOR integers floor((r + 1) * 2^(8b-2)), with the NA code for excluded SNPs.
template <class T>
static void encode_tail(const double* tl, size_t x, size_t M, const vector<SnpStats>& st, T* out, int nbytes) {
    const double scale = ldexp(1.0, 8 * nbytes - 2);
    const T NA = T(T(0xD0) << (8 * (nbytes - 1)));
    const bool xbad = st[x].na || st[x].mono;
    for (size_t y = x + 1; y < M; y++) {
        T v;
        if (xbad || st[y].na || st[y].mono) v = NA;
        else {
            double r = tl[y - x - 1];
            r = r > 1.0 ? 1.0 : (r < -1.0 ? -1.0 : r);
            v = T(floor((r + 1.0) * scale));
        }
        *out++ = v;
    }
}

// Writes the BCOR v1.1 file: header, SNP metadata, then the lower triangle column by column.
void write_bcor(const string& fn, const LDMatrix& R, const vector<Snp>& snps, const vector<SnpStats>& st,
                uint32_t n_samples, const string& comp, int nt) {
    uint8_t code; int nb = bcor_bytes(comp, code);
    const size_t M = R.size();
    string meta;
    for (size_t i = 0; i < M; i++) {
        const Snp& s = snps[i];
        uint32_t L = 20 + s.rsid.size() + s.chrom.size() + s.a1.size() + s.a2.size(), idx = i, pos = s.pos;
        uint16_t lr = s.rsid.size(), lc = s.chrom.size(); uint32_t l1 = s.a1.size(), l2 = s.a2.size();
        meta.append((char*)&L, 4); meta.append((char*)&idx, 4);
        meta.append((char*)&lr, 2); meta += s.rsid; meta.append((char*)&pos, 4);
        meta.append((char*)&lc, 2); meta += s.chrom;
        meta.append((char*)&l1, 4); meta += s.a1; meta.append((char*)&l2, 4); meta += s.a2;
    }
    uint64_t corr_off = 32 + meta.size();
    uint64_t npairs = uint64_t(M) * (M ? M - 1 : 0) / 2;
    uint64_t fsize = corr_off + npairs * nb;
    uint32_t ns = n_samples, nm = M;
    OutFile out(fn);
    out.write("bcor1.1", 7); out.write(&fsize, 8); out.write(&ns, 4); out.write(&nm, 4);
    out.write(&code, 1); out.write(&corr_off, 8);
    out.write(meta.data(), meta.size());
    const size_t COLS = std::max<size_t>(16, std::min<size_t>(512, (size_t(32) << 20) / (8 * std::max<size_t>(M, 1))));
    vector<vector<uint8_t>> buf(COLS);
    vector<double> blk(COLS * std::max<size_t>(M, 1));
    for (size_t a = 0; a + 1 < M; a += COLS) {
        size_t b = std::min(M - 1, a + COLS);
        R.tails(a, b, blk.data());
#pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
        for (size_t x = a; x < b; x++) {
            const double* row = &blk[(x - a) * M];
            auto& v = buf[x - a]; v.resize((M - x - 1) * nb);
            switch (nb) {
                case 1: encode_tail(row, x, M, st, (uint8_t*)v.data(), 1); break;
                case 2: encode_tail(row, x, M, st, (uint16_t*)v.data(), 2); break;
                case 4: encode_tail(row, x, M, st, (uint32_t*)v.data(), 4); break;
                default: encode_tail(row, x, M, st, (uint64_t*)v.data(), 8); break;
            }
        }
        for (size_t x = a; x < b; x++) out.write(buf[x - a].data(), buf[x - a].size());
    }
    out.done();
}
