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
grep -q avx_vnni /proc/cpuinfo && kernels+=("avxvnni")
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
with_incl() { # name FILE: the dataset's master gets the incl column FILE (n_samples = its number of lines)
  head -n 1 $1.master | grep -q ';incl;' && return 0
  python3 - "$W/$1.master" "$2" <<'E'
import sys; f, inc = sys.argv[1:3]; L = open(f).read().split("\n")
h = L[0].split(";"); v = L[1].split(";"); h.insert(4, "incl"); v.insert(4, inc); v[-1] = str(sum(1 for _ in open(inc)))
open(f, "w").write(";".join(h) + "\n" + ";".join(v) + "\n")
E
}
# a sample subset: 300 of 1,000 samples (decoded sample by sample)
gen incl 1000 200 1
[ -f s.incl ] || python3 -c "import random; random.seed(1); open('$W/s.incl','w').write(''.join(f'S{i}\n' for i in sorted(random.sample(range(1,1001),300))))"
with_incl incl $W/s.incl
# nearly all samples (993 of 1,003: every sample is decoded, the 10 others dropped): the first, the last, two
# neighbours and six more left out; imputed, with missing values, hard calls with missing values, phased
[ -f d.incl ] || python3 -c "import random; random.seed(3); out = {1, 1003, 500, 501} | set(random.sample(range(2, 1003), 6)); open('$W/d.incl','w').write(''.join(f'S{i}\n' for i in range(1, 1004) if i not in out))"
gen gS1 1003 300 31 PROFILE=imputed FLIP=0.3
gen gS2 1003 300 32 PROFILE=imputed MISSALL=0.004
gen gS3 1003 300 33 PROFILE=hardcall MISSALL=0.004
gen gS4 1003 200 34 PHASED=1 PROFILE=imputed FLIP=0.3
for n in gS1 gS2 gS3 gS4; do with_incl $n $W/d.incl; done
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
for n in small sub incl gD1 gD2 gD3h gD2f gD1o gD3g gC gCm gS1 gS2 gS3 gS4; do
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
for n in gD1o gD2f gD3h incl gS1 gS2; do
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
# the safety nets of the new binary (skipped for a binary without them): the spot check runs and agrees; a wrong
# kernel is refused by the self-check (FASTLD_FAULT=1: a warning, the same output), and, used unchecked
# (FASTLD_FAULT=2), stopped by the spot check before anything is written; no NAME.tmp is left behind
mb=$(master_for gD1 base); mn=$(master_for gD1 new)
"$NEW" --in-files $mn --write-text > new.log 2>&1 || true
if grep -q '^- Spot check' new.log; then
  ok() { if "$@"; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL: safety: $*"; fi; }
  rm -f out.base.ld out.new.ld
  "$BASE" --in-files $mb --write-text >/dev/null 2>&1 || true
  "$NEW" --in-files $mn --write-text > new.log 2>&1 || true
  ok grep -q '^- Spot check *: [0-9]* correlations recomputed from the genotypes, identical' new.log
  rm -f out.new.ld
  FASTLD_FAULT=1 "$NEW" --in-files $mn --write-text > new.log 2> new.err || true
  ok grep -q 'faulty (test) dense kernel failed its self-check' new.err
  ok cmp -s out.base.ld out.new.ld
  rm -f out.new.ld; rc=0
  FASTLD_FAULT=2 "$NEW" --in-files $mn --write-text > new.log 2> new.err || rc=$?
  ok test $rc -ne 0
  ok grep -q '^Error : spot check: r(' new.err
  ok test ! -e out.new.ld
  ok test ! -e out.new.ld.tmp
  FASTLD_FAULT=2 FASTLD_SPOT=0 "$NEW" --in-files $mn --write-text > new.log 2>&1 || true
  ok test -s out.new.ld
  if cmp -s out.base.ld out.new.ld; then fail=$((fail+1)); echo "FAIL: safety: the faulty kernel changed nothing"; else pass=$((pass+1)); fi
  # an output that cannot be created stops the run before the genotypes are read
  sed -e "s#;$W/out.new.ld;#;$W/no-such-folder/x.ld;#" $mn > bad.master; rc=0
  "$NEW" --in-files bad.master --write-text > new.log 2> new.err || rc=$?
  ok test $rc -ne 0
  ok grep -q '^Error : cannot write' new.err
  if grep -q 'Parsing dosages' new.log; then fail=$((fail+1)); echo "FAIL: safety: unwritable output found only after parsing"; else pass=$((pass+1)); fi
fi
echo "golden: $pass passed, $fail failed (kernels: default ${kernels[*]:1})"
[ $fail -eq 0 ]
