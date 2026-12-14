#!/bin/bash
# Xi'an corrected-weather rerun, after eplus_dataset.py: optimisation chain, checks, WLC, Radiance v3.
cd /home/user/rerun_xian/scripts
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=/home/user/venv/bin:$PATH LCBF_ROOT=/home/user/rerun_xian
echo "chain start $(date -u +%T)"; bash run_chain_v3.sh Xian; echo "chain end $(date -u +%T)"
python3 clf_test_v3.py Xian > /home/user/rerun_xian/clf.log 2>&1; echo "clf $? $(date -u +%T)"
python3 stats_v3.py Xian > /home/user/rerun_xian/stats.log 2>&1; echo "stats $? $(date -u +%T)"
python3 eq10_compare_v3.py Xian > /home/user/rerun_xian/eq10.log 2>&1; echo "eq10 $? $(date -u +%T)"
python3 wlc_v3.py Xian > /home/user/rerun_xian/wlc.log 2>&1; echo "wlc $? $(date -u +%T)"
python3 run_radiance_v3.py Xian D0 D0_ECL O1 O2 B1_best B4_a0 B4_a0.05 > /home/user/rerun_xian/rv3.log 2>&1; echo "rv3 $? $(date -u +%T)"
echo DONE
