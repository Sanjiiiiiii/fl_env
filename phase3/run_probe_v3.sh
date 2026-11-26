#!/bin/bash
# (1) 線形プローブ付きで FedAvg の脅威グリッドを再実行 (共有層そのものの被害を見る)
# (2) BOBA 前提の切り分け (a)〜(e) を α=0.5 / 0.1 で
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fl_env
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
OUT=../outputs/phase3_v3
BP=../outputs/phase3_v3/boba_ablation
mkdir -p $OUT $BP
COMMON="--device cpu --rounds 60 --alpha 0.5 --algos fedper --mal_select random --out $OUT"
D="--rounds 60 --dump 1 5 10 20 30 60 --out $BP"
{
for s in 42 43 44; do
  echo "python run_grid.py $COMMON --seeds $s --aggregators fedavg --attacks none label_flip targeted_flip alie ipm > $OUT/log_fedavg_s$s.txt 2>&1"
  echo "python run_grid.py $COMMON --seeds $s --aggregators local --attacks none > $OUT/log_local_s$s.txt 2>&1"
done
for al in 0.5 0.1; do
  echo "python boba_premise.py $D --alpha $al --label a_fedsgd_full_a$al  --share full  --opt sgd  --batch 0  --steps 1 --lr 0.1  > $BP/log_a_$al.txt 2>&1"
  echo "python boba_premise.py $D --alpha $al --label b_sgd_full_a$al     --share full  --opt sgd  --batch 32 --steps 0 --lr 0.05 > $BP/log_b_$al.txt 2>&1"
  echo "python boba_premise.py $D --alpha $al --label c_adam_full_a$al    --share full  --opt adam --batch 32 --steps 0 --lr 0.001 > $BP/log_c_$al.txt 2>&1"
  echo "python boba_premise.py $D --alpha $al --label d_adam_split_a$al   --share split --opt adam --batch 32 --steps 0 --lr 0.001 > $BP/log_d_$al.txt 2>&1"
  echo "python boba_premise.py $D --alpha $al --label e_fedsgd_split_a$al --share split --opt sgd  --batch 0  --steps 1 --lr 0.1  > $BP/log_e_$al.txt 2>&1"
done
} | xargs -P 5 -I{} bash -c "{}"
echo ALL DONE
