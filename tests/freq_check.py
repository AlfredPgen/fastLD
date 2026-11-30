#!/usr/bin/env python3
"""fastLD --write-freq against the generator's numerators (PREFIX.k.npy, PREFIX.pv.npy, PREFIX.miss.npy): per SNP the
allele2 frequency sx / (2 den n) and the dosage variance (n sxx - sx^2) / (n den)^2 over the samples with a value,
IMPUTE's info score 1 - sum pv / (2 n f (1 - f) den^2) (1 for a monomorphic SNP), and the SNP names and alleles in
Z-file order.

usage: freq_check.py PREFIX FREQ_FILE DEN [FIRST]   (DEN = 2^bits - 1 of the generated BGEN; FIRST: only the first
                                                    FIRST samples, as an incl file of S1..SFIRST selects them)
exit status 1 unless every frequency and variance is within 1e-7 (relative) of the exact value and every info within
1e-5 (it is printed to 6 significant digits).
"""
import sys
import numpy as np

pre, ff, den = sys.argv[1], sys.argv[2], float(sys.argv[3])
first = int(sys.argv[4]) if len(sys.argv) > 4 else None
K = np.load(pre + ".k.npy").astype(np.float64)[:first]
O = ~np.load(pre + ".miss.npy").astype(bool)[:first]
PV = np.where(O, np.load(pre + ".pv.npy").astype(np.float64)[:first], 0.0)
K = np.where(O, K, 0.0)
n = O.sum(0).astype(np.float64)
sx, sxx, spv = K.sum(0), (K * K).sum(0), PV.sum(0)
z = [l.split() for l in open(pre + ".z").read().splitlines()[1:]]
rows = [l.split() for l in open(ff).read().splitlines()]
if rows[0] != ["rsid", "allele1", "allele2", "allele2_freq", "allele2_var", "info"]:
    sys.exit(f"freq_check: header {rows[0]}")
rows = rows[1:]
if len(rows) != len(z) or len(z) != K.shape[1]:
    sys.exit(f"freq_check: {len(rows)} rows, {len(z)} Z-file SNPs, {K.shape[1]} generated")
worst, worst_info, info_min = 0.0, 0.0, 1.0
for j, r in enumerate(rows):
    if r[:3] != [z[j][0], z[j][3], z[j][4]]:
        sys.exit(f"freq_check: row {j + 1} is {r[:3]}, the Z file has {z[j][0]} {z[j][3]} {z[j][4]}")
    if n[j] == 0:
        if r[3:] != ["NA", "NA", "NA"]:
            sys.exit(f"freq_check: {r[0]} has no sample with a value but {r[3:]}")
        continue
    f = sx[j] / (2 * den * n[j])
    v = (n[j] * sxx[j] - sx[j] ** 2) / (n[j] * den) ** 2
    for got, want in ((float(r[3]), f), (float(r[4]), v)):
        worst = max(worst, abs(got - want) / abs(want) if want else abs(got))
    hw = 2 * n[j] * f * (1 - f) * den * den
    info = 1.0 - spv[j] / hw if hw > 0 else 1.0
    worst_info = max(worst_info, abs(float(r[5]) - info))
    info_min = min(info_min, info)
print(f"{len(rows)} SNPs, largest relative difference {worst:.1e}, info largest difference {worst_info:.1e} (lowest info {info_min:.3f})")
sys.exit(0 if worst < 1e-7 and worst_info < 1e-5 else 1)
