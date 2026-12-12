#!/bin/bash
LCBF_ROOT="${LCBF_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
# Resumable driver of the v2 pipeline: each step is skipped when its output already exists.
cd "$LCBF_ROOT"/scripts; export PYTHONWARNINGS=ignore
O="$LCBF_ROOT"/outputs
step() { # case stage marker
  local c=$1 s=$2 m=$3
  if [ -e "$m" ]; then echo "skip $c $s"; return; fi
  echo "run $c $s $(date -u +%T)"; python3 optimise_v2.py $c $s >> /tmp/opt_$c.log 2>&1
}
chain() {
  local c=$1; local d=$O/${c,,}/optimisation_v2
  step $c data $d/dataset_600.csv; step $c surr $d/surrogates.pkl; step $c b1 $d/b1_results.json; step $c b4 $d/b4_results.json
  step $c moo $d/moo_results.json; step $c final $d/final_designs.json; step $c ctrl $d/control_records.json; step $c land $d/landscape.json
  step $c b2 $d/b2_results.json; step $c b3 $d/b3_results.json; step $c eplus $d/eplus_resim.json
  [ -e $O/${c,,}/uncertainty_v2/mc_results.json ] || python3 mc_v2.py $c mc 10000 >> /tmp/mc_$c.log 2>&1
  [ -e $O/${c,,}/uncertainty_v2/sobol_results.json ] || python3 mc_v2.py $c sobol >> /tmp/mc_$c.log 2>&1
}
case "$1" in
  eplus) [ -e $O/xian/correction_v2/correction_v2.pkl ] || python3 eplus_dataset.py Xian >> /tmp/epd_Xian.log 2>&1 ;;
  *) chain $1 ;;
esac
echo "done $1 $(date -u +%T)"
