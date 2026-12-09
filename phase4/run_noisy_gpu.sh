#!/bin/bash
# スコアの役割を確かめる: ラベルにノイズの多い正直なクライアントを混ぜる (2026-12-08, GPU)。
#   20 人中 4 人が攻撃者枠 (今回は攻撃なし = 正直にふるまう)、残り 16 人のうち 4 人のラベルに
#   ノイズ (割合 0.4 / 0.8 を別のクラスに置き換え, 固定)。
#   DEFT-FL (GPFL + KD λ≤0.3 + 向きで選ぶ MK) の重み: スコアのみ / スコア × データ数 / データ数のみ。
#   選別の効果と切り分けるため、選別なし (重み付き平均のみ) でも スコア × データ数 / データ数のみ を回す。
#   設定は run_compare_gpu.sh と同じ (α=0.5, 60 ラウンド, Adam, seed 42/43/44)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_noisy
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --mal_select random --algo gpfl --kd 1 --kd_lambda_max 0.3 --attack none --noisy_clients 4 \
    --out $OUT "$@" > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
{
for s in 42 43 44; do
  for r in 0.8 0.4; do
    for w in score score_size size; do
      echo "job mknw_${w}_r${r}_s$s --aggregator multikrum_nw --weighting $w --noise_rate $r --seed $s"
    done
    for w in score_size size; do
      echo "job avg_${w}_r${r}_s$s --aggregator fedavg --weighting $w --noise_rate $r --seed $s"
    done
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
