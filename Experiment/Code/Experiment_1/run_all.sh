#!/usr/bin/env bash
# [실험 1] baseline + 수정안(ablation) 전체 실행
#
# - 모든 설정을 같은 조건(CPU, 스레드 2개)으로 돌리고, JOBS개씩 동시에 실행한다.
# - 각 줄 = "설정 이름  환경변수...". baseline에서 한 가지만 바꾼다.
# - 로그: Experiment/Results/Experiment_1/Data/logs/{설정}.log
# - 결과: Experiment/Results/Experiment_1/Data/{설정}/ + summary.csv (evaluate.save_run)
#
# 실행 (Assignment 4 폴더에서):
#     bash Experiment/Code/Experiment_1/run_all.sh              # 전체
#     bash Experiment/Code/Experiment_1/run_all.sh clean pool_max   # 일부만
# 마지막 줄 pool_attn_vocab50k는 효과가 확인된 두 수정안의 조합 (2026-12-02 추가)
set -euo pipefail
cd "$(dirname "$0")/../../.."                       # Assignment 4/
PY=${PY:-.venv/bin/python}
JOBS=${JOBS:-4}
export NUM_THREADS=${NUM_THREADS:-2}
LOGS=Experiment/Results/Experiment_1/Data/logs
mkdir -p "$LOGS"

RUNS=$(cat <<'EOF'
baseline
clean          CLEAN_TEXT=1
pool_max       POOLING=max
pool_attn      POOLING=attn
pool_cls       POOLING=cls
vocab_30k      VOCAB_LIMIT=30000
vocab_50k      VOCAB_LIMIT=50000
vocab_10k      VOCAB_LIMIT=10000
baseline_seed1 SEED=1
baseline_seed2 SEED=2
pool_attn_vocab50k POOLING=attn VOCAB_LIMIT=50000
EOF
)

if [ $# -gt 0 ]; then                               # 이름을 주면 그 설정만
    RUNS=$(echo "$RUNS" | awk -v names=" $* " 'index(names, " " $1 " ")')
fi

echo "$RUNS" | xargs -P "$JOBS" -L 1 bash -c '
    name=$0
    echo "[$(date +%H:%M:%S)] start $name"
    env SETTING="$name" "$@" '"$PY"' -u Experiment/Code/Experiment_1/train_transformer.py \
        > '"$LOGS"'/"$name".log 2>&1 \
        && echo "[$(date +%H:%M:%S)] done  $name" \
        || echo "[$(date +%H:%M:%S)] FAIL  $name (see log)"
'
echo "all finished"
