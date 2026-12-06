#!/bin/bash
# DEFT-FL (初期案) とベースラインの比較 (2026-12-06, GPU)。
#   α=0.5, 20 人中 4 人が攻撃者 (無作為), 60 ラウンド, Adam, seed 42/43/44。GPFL は lamda 0.001, mu 0。
#   手法 (ラベル: 中身)
#     local       : FedPer, 連合なし (下限)
#     fedavg      : FedPer + FedAvg
#     gpfl        : GPFL + FedAvg
#     mk          : FedPer + Multi-Krum (普通)
#     fedkper     : FedPer + KD + スコア重み + FedAvg
#     deftfl      : GPFL + KD + スコア重み + 向きで選ぶ Multi-Krum   (提案)
#     deftfl_per  : FedPer + KD + スコア重み + 向きで選ぶ Multi-Krum (土台を FedPer にした版)
#     abl_nokd    : DEFT-FL から KD を外す
#     abl_noscore : DEFT-FL のスコア重みをデータ数重みに戻す
#     abl_mk      : DEFT-FL の選別を普通の Multi-Krum にする
#   攻撃: なし / Label-flip / ALIE / IPM。スコアを使う手法には、Label-flip + スコア偽装 (最大スコア申告) も回す。
# GPU の結果は CPU の結果と混ぜない。止まったら同じコマンドで続きから再開できる。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_compare
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --mal_select random --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
declare -A M=(
  [fedavg]="--algo fedper --aggregator fedavg"
  [gpfl]="--algo gpfl --aggregator fedavg"
  [mk]="--algo fedper --aggregator multikrum"
  [fedkper]="--method fedkper"
  [deftfl]="--method deftfl"
  [deftfl_per]="--algo fedper --kd 1 --weighting score --aggregator multikrum_nw"
  [abl_nokd]="--algo gpfl --kd 0 --weighting score --aggregator multikrum_nw"
  [abl_noscore]="--algo gpfl --kd 1 --weighting size --aggregator multikrum_nw"
  [abl_mk]="--algo gpfl --kd 1 --weighting score --aggregator multikrum"
)
SCORED="fedkper deftfl deftfl_per abl_nokd abl_mk"
{
for s in 42 43 44; do
  echo "job local_none_s$s --algo fedper --aggregator local --attack none --seed $s"
  for m in deftfl deftfl_per fedkper fedavg gpfl mk abl_nokd abl_noscore abl_mk; do
    for atk in none label_flip alie ipm; do
      echo "job ${m}_${atk}_s$s ${M[$m]} --attack $atk --seed $s"
    done
  done
  for m in $SCORED; do
    echo "job ${m}_spoof_s$s ${M[$m]} --attack label_flip --score_attack max --seed $s"
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
