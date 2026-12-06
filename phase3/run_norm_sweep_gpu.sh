#!/bin/bash
# 更新ノルムとデータ数の関係の記録 + 向きだけで選ぶ Multi-Krum (multikrum_nw) の検証 (2026-12-05, GPU)。
#   FedPer, Adam, α=0.5, 20 人中 4 人が攻撃者, 60 ラウンド, seed 42/43/44。
#   (1) 記録: FedAvg 攻撃なし (各クライアントの更新ノルム)、Multi-Krum 攻撃なし・攻撃者 40% の組 (誰が排除されたか)。
#       どちらも既存の結果と同じ設定なので、精度は既存と完全に一致するはず (ノルム等が追加で記録される)。
#   (2) multikrum_nw: 攻撃者 {実際 10%, 実際 40%} × {なし, Label-flip, ALIE, IPM}
#                     + 実際 10% + 申告 40% × {なし, Label-flip, ALIE}
#   (3) IPM の基準: FedAvg (10%)、Multi-Krum / 加重 Multi-Krum (10%, 40%)
# 結果は run_share_sweep_gpu.sh などと同じ出力先に置く (基準を共有するため)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase3_share_gpu
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock_norm; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --algo fedper --alpha 0.5 --rounds 60 --optimizer adam \
    --mal_select share --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
for s in 42 43 44; do
  echo "job norm_fedavg_none_sh0.1_s$s --aggregator fedavg --attack none --mal_share 0.1 --seed $s"
  echo "job norm_multikrum_none_sh0.4_s$s --aggregator multikrum --attack none --mal_share 0.4 --seed $s"
  for sh in 0.1 0.4; do for atk in none label_flip alie ipm; do
    echo "job multikrum_nw_${atk}_sh${sh}_s$s --aggregator multikrum_nw --attack $atk --mal_share $sh --seed $s"
  done; done
  for atk in none label_flip alie; do
    echo "job multikrum_nw_${atk}_sh0.1_rep0.4_s$s --aggregator multikrum_nw --attack $atk --mal_share 0.1 --report_share 0.4 --seed $s"
  done
  echo "job fedavg_ipm_sh0.1_s$s --aggregator fedavg --attack ipm --mal_share 0.1 --seed $s"
  for agg in multikrum multikrum_w; do for sh in 0.1 0.4; do
    echo "job ${agg}_ipm_sh${sh}_s$s --aggregator $agg --attack ipm --mal_share $sh --seed $s"
  done; done
done | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE_norm
