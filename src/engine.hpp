#pragma once
#include "common.hpp"
#include "output.hpp"

// Seconds spent decoding and computing, and whether an exact integer path computed the matrix.
struct Timing { double parse = 0, ld = 0; bool exact = true; };

std::unique_ptr<LDMatrix> compute_ld(const Source& src, size_t M, const Opts& o, vector<SnpStats>& st, Timing& tm);
void spot_check(const Source& src, const LDMatrix& R, const vector<Snp>& snps, const vector<SnpStats>& st, bool exact);
void print_stats(const Source& src, size_t M, int nt);
