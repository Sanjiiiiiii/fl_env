#!/bin/bash
# 線形プローブ付き脅威グリッド (run_probe_v3.sh の (1) 部分) を GPU で回す版 (2026-12-02)。
#   FedPer, Adam, α=0.5, 20 人中 4 人が無作為に攻撃者, 60 ラウンド, seed 42/43/44。
#   FedAvg × {none, label_flip, targeted_flip, alie, ipm} と Local × none の計 18 件。
# GPU (RX 7800 XT, ROCm) は同じ設定なら毎回同じ結果になることを確認済み。
# ただし CPU の結果とは一致しないので、phase3_v2 など CPU の結果とは混ぜない。
# 終わったものは done/ に印が残る。止まったら同じコマンドで続きから再開できる。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase3_v3_gpu
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --algo fedper --alpha 0.5 --rounds 60 --optimizer adam \
    --mal_select random --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
for s in 42 43 44; do
  echo "job local_none_s$s --aggregator local --attack none --seed $s"
  for atk in none label_flip targeted_flip alie ipm; do
    echo "job fedavg_${atk}_s$s --aggregator fedavg --attack $atk --seed $s"
  done
done | xargs -P ${PARALLEL:-2} -I{} bash -c "{}"
touch $OUT/ALL_DONE
