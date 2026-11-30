#!/usr/bin/env python3
"""fastLD --write-freq against the generator's dosage numerators (PREFIX.k.npy, PREFIX.miss.npy): per SNP the allele2
frequency sx / (2 den n) and the dosage variance (n sxx - sx^2) / (n den)^2 over the samples with a value, and the
SNP names and alleles in Z-file order.

usage: freq_check.py PREFIX FREQ_FILE DEN        (DEN = 2^bits - 1 of the generated BGEN)
exit status 1 unless every value is within 1e-7 (relative) of the exact one.
"""
import sys
import numpy as np

pre, ff, den = sys.argv[1], sys.argv[2], float(sys.argv[3])
K = np.load(pre + ".k.npy").astype(np.float64)
O = ~np.load(pre + ".miss.npy").astype(bool)
K = np.where(O, K, 0.0)
n = O.sum(0).astype(np.float64)
sx, sxx = K.sum(0), (K * K).sum(0)
z = [l.split() for l in open(pre + ".z").read().splitlines()[1:]]
rows = [l.split() for l in open(ff).read().splitlines()]
if rows[0] != ["rsid", "allele1", "allele2", "allele2_freq", "allele2_var"]:
    sys.exit(f"freq_check: header {rows[0]}")
rows = rows[1:]
if len(rows) != len(z) or len(z) != K.shape[1]:
    sys.exit(f"freq_check: {len(rows)} rows, {len(z)} Z-file SNPs, {K.shape[1]} generated")
worst = 0.0
for j, r in enumerate(rows):
    if r[:3] != [z[j][0], z[j][3], z[j][4]]:
        sys.exit(f"freq_check: row {j + 1} is {r[:3]}, the Z file has {z[j][0]} {z[j][3]} {z[j][4]}")
    if n[j] == 0:
        if r[3:] != ["NA", "NA"]:
            sys.exit(f"freq_check: {r[0]} has no sample with a value but {r[3:]}")
        continue
    f = sx[j] / (2 * den * n[j])
    v = (n[j] * sxx[j] - sx[j] ** 2) / (n[j] * den) ** 2
    for got, want in ((float(r[3]), f), (float(r[4]), v)):
        worst = max(worst, abs(got - want) / abs(want) if want else abs(got))
print(f"{len(rows)} SNPs, largest relative difference {worst:.1e}")
sys.exit(0 if worst < 1e-7 else 1)
