#!/usr/bin/env bash
# Golden test (exactness contract R2): NEW_BIN must produce byte-identical text and BCOR files
# (all four compression levels) to BASELINE_BIN, for 1 and 4 threads and every kernel available
# on this CPU, on 8-bit BGEN data without missing values (the exact integer path).
# usage: tests/golden.sh BASELINE_BIN NEW_BIN        (WORKDIR=... to choose the scratch dir)
set -euo pipefail
BASE=$(readlink -f "$1"); NEW=$(readlink -f "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
W=${WORKDIR:-/tmp/fastLD-golden}; mkdir -p "$W"; cd "$W"
GEN="python3 $HERE/make_bgen.py"

kernels=("")
grep -q avx512bw /proc/cpuinfo && kernels+=("avx512bw")
grep -q avx2 /proc/cpuinfo && kernels+=("avx2")
kernels+=("scalar")

gen() { # name N M seed [ENV...]
  local n=$1 N=$2 M=$3 s=$4; shift 4
  [ -f $n.master ] || env "$@" $GEN $W/$n $N $M $s >/dev/null
}

# datasets -------------------------------------------------------------------------------
gen small 1000 200 1
gen sub 1000 200 1
[ -f sub_full.z ] || cp sub.z sub_full.z
{ echo "rsid chromosome position allele1 allele2"; for r in 50 2 9 120 7 199; do grep "^rs$r " sub_full.z; done; } > sub.z
gen incl 1000 200 1
[ -f s.incl ] || python3 -c "import random; random.seed(1); open('$W/s.incl','w').write(''.join(f'S{i}\n' for i in sorted(random.sample(range(1,1001),300))))"
if ! grep -q incl incl.master; then
  python3 - "$W/incl.master" "$W/s.incl" <<'E'
import sys; f, inc = sys.argv[1:3]; L = open(f).read().split("\n")
h = L[0].split(";"); v = L[1].split(";"); h.insert(4, "incl"); v.insert(4, inc); v[-1] = "300"
open(f, "w").write(";".join(h) + "\n" + ";".join(v) + "\n")
E
fi
gen gD1 2000 400 11 PROFILE=dense
gen gD2 2000 400 12 PROFILE=imputed
gen gD3h 2000 400 13 PROFILE=hardcall
gen gD2f 1999 400 14 PROFILE=imputed FLIP=0.5
gen gD1o 1999 400 15 PROFILE=dense FLIP=0.3
gen gD3g 2000 400 17 PROFILE=hardgcd FLIP=0.3
# copies of earlier SNPs: the same and allele-swapped numerators, chains, near and far, across decode batches (256)
# and writer blocks (text 256 rows, BCOR 512 columns); gCm adds a SNP with missing values after them (copies stored)
COPIES="DUPPREV=11,12,101,700,1201 NEGPREV=21,22,702,1202 NEGCOPY=45:5,350:200,520:505,1050:1040,780:770,1000:990
 COPY=40:5,260:250,300:30,301:300,600:500,1100:1000,1299:0,530:515,777:770,900:640,64:63,65:63,1030:1020,250:249"
gen gC 1000 1300 23 PROFILE=imputed FLIP=0.3 $COPIES
gen gCm 1000 1300 23 PROFILE=imputed FLIP=0.3 $COPIES MISSFIX=1290:5

# runs -------------------------------------------------------------------------------------
pass=0; fail=0
master_for() { # dataset tool -> master with outputs redirected
  local n=$1 t=$2
  sed -e "s#;$W/$n.ld;#;$W/out.$t.ld;#" -e "s#;$W/$n.bcor;#;$W/out.$t.bcor;#" $n.master > $n.$t.master
  echo $n.$t.master
}
for n in small sub incl gD1 gD2 gD3h gD2f gD1o gD3g gC gCm; do
  mb=$(master_for $n base); mn=$(master_for $n new)
  for th in 1 4; do
    for k in "${kernels[@]}"; do
      for mode in text ultra-low low medium high; do
        if [ $mode = text ]; then args=(--write-text); f=ld; else args=(--write-bcor --compression $mode); f=bcor; fi
        rm -f out.base.$f out.new.$f
        FASTLD_KERNEL=$k "$BASE" --in-files $mb "${args[@]}" --read-only-bgen --n-threads $th >/dev/null 2>&1 || true
        FASTLD_KERNEL=$k "$NEW"  --in-files $mn "${args[@]}" --read-only-bgen --n-threads $th >/dev/null 2>&1 || true
        if [ -s out.base.$f ] && cmp -s out.base.$f out.new.$f; then pass=$((pass+1))
        else fail=$((fail+1)); echo "FAIL: $n threads=$th kernel=${k:-default} $mode"; fi
      done
    done
  done
done
# engine variants of the new binary (sparse fold-back, aggressive sparse threshold) vs baseline
for n in gD2 gD2f; do
  mb=$(master_for $n base); mn=$(master_for $n new)
  for var in FASTLD_SPARSE_MIN=100000 FASTLD_SPARSE=0.5 FASTLD_SPARSE=0; do
    for th in 1 4; do
      for mode in text medium; do
        if [ $mode = text ]; then args=(--write-text); f=ld; else args=(--write-bcor --compression $mode); f=bcor; fi
        rm -f out.base.$f out.new.$f
        "$BASE" --in-files $mb "${args[@]}" --n-threads $th >/dev/null 2>&1 || true
        env $var "$NEW" --in-files $mn "${args[@]}" --n-threads $th >/dev/null 2>&1 || true
        if [ -s out.base.$f ] && cmp -s out.base.$f out.new.$f; then pass=$((pass+1))
        else fail=$((fail+1)); echo "FAIL: $n threads=$th $var $mode"; fi
      done
    done
  done
done
# --memory blocked mode (small forced blocks) vs baseline
for n in gD1o gD2f gD3h incl; do
  mb=$(master_for $n base); mn=$(master_for $n new)
  for th in 1 4; do
    for mode in text medium; do
      if [ $mode = text ]; then args=(--write-text); f=ld; else args=(--write-bcor --compression $mode); f=bcor; fi
      rm -f out.base.$f out.new.$f
      "$BASE" --in-files $mb "${args[@]}" --n-threads $th >/dev/null 2>&1 || true
      FASTLD_MEM_A=70 FASTLD_MEM_B=23 "$NEW" --in-files $mn "${args[@]}" --n-threads $th --memory 0.000001 >/dev/null 2>&1 || true
      if [ -s out.base.$f ] && cmp -s out.base.$f out.new.$f; then pass=$((pass+1))
      else fail=$((fail+1)); echo "FAIL: $n threads=$th --memory blocked $mode"; fi
      # a block size from the limit itself (rounded to a multiple of 16), and a B stream wider than 256
      for var in "FASTLD_MEM_B=8" "FASTLD_MEM_A=70 FASTLD_MEM_B=300"; do
        rm -f out.new.$f
        mem=0.0155; [ "$var" = "FASTLD_MEM_B=8" ] || mem=0.000001
        env $var "$NEW" --in-files $mn "${args[@]}" --n-threads $th --memory $mem >/dev/null 2>&1 || true
        if [ -s out.base.$f ] && cmp -s out.base.$f out.new.$f; then pass=$((pass+1))
        else fail=$((fail+1)); echo "FAIL: $n threads=$th --memory $mem $var $mode"; fi
      done
    done
  done
done
# copies: all 29 found in gC, none kept in gCm; engine variants and --memory blocked mode (window, kept rows, re-reads)
for spec in "gC 29" "gCm 0"; do
  read -r n want <<< "$spec"
  c=$("$NEW" --in-files $(master_for $n new) --write-text 2>/dev/null | sed -n 's/^- Copies *: \([0-9]*\).*/\1/p')
  if [ "${c:-0}" = "$want" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: $n copies found: ${c:-0} (want $want)"; fi
done
for n in gC gCm; do
  mb=$(master_for $n base); mn=$(master_for $n new)
  for th in 1 4; do
    for mode in text medium; do
      if [ $mode = text ]; then args=(--write-text); f=ld; else args=(--write-bcor --compression $mode); f=bcor; fi
      rm -f out.base.$f
      "$BASE" --in-files $mb "${args[@]}" --n-threads $th >/dev/null 2>&1 || true
      for var in "FASTLD_COPIES=0" "FASTLD_COPY_WINDOW=3" "FASTLD_SPARSE=0" "FASTLD_SPARSE=0.5" "FASTLD_COPY_KEEP=100000000" \
                 "FASTLD_MEM_A=70 FASTLD_MEM_B=23" "FASTLD_MEM_A=208" "FASTLD_MEM_A=70 FASTLD_COPY_WINDOW=1300" \
                 "FASTLD_MEM_A=200 FASTLD_COPY_KEEP=0" "FASTLD_MEM_A=200 FASTLD_AHEAD=700" "FASTLD_MEM_A=70 FASTLD_AHEAD=300 FASTLD_COPIES=0" \
                 "FASTLD_MEM_A=64 FASTLD_SPARSE=0.5" "FASTLD_MEM_A=70 FASTLD_BSPARSE=0" "MEMORY=0.021"; do
        # MEMORY=x: --memory x with the block size and the sparse lists from the limit itself (x <= 0.021 GB here)
        mem=(); case "$var" in *MEM_A*) mem=(--memory 0.000001);; MEMORY=*) mem=(--memory "${var#MEMORY=}");; esac
        rm -f out.new.$f
        env $var "$NEW" --in-files $mn "${args[@]}" --n-threads $th ${mem[@]+"${mem[@]}"} >/dev/null 2>&1 || true
        if [ -s out.base.$f ] && cmp -s out.base.$f out.new.$f; then pass=$((pass+1))
        else fail=$((fail+1)); echo "FAIL: $n threads=$th $var ${mem[*]+${mem[*]}} $mode"; fi
      done
    done
  done
done
echo "golden: $pass passed, $fail failed (kernels: default ${kernels[*]:1})"
[ $fail -eq 0 ]
