#!/bin/bash
# 脅威モデル強化の比較 (2026-11-25)。FedPer, α=0.5, 悪意クライアント無作為, seed 3 本。
# 4 プロセス並列 x 4 スレッド (CPU 16 コア想定)。
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fl_env
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=../outputs/phase3_v2
COMMON="--device cpu --rounds 60 --alpha 0.5 --algos fedper --mal_select random --out $OUT"
{
for s in 42 43 44; do
  for agg in fedavg multikrum; do
    echo "python run_grid.py $COMMON --seeds $s --aggregators $agg --attacks none label_flip targeted_flip alie > $OUT/log_${agg}_s$s.txt 2>&1"
  done
  echo "python run_grid.py $COMMON --seeds $s --aggregators local --attacks none > $OUT/log_local_s$s.txt 2>&1"
done
} | xargs -P 4 -I{} bash -c "{}"
echo ALL DONE
