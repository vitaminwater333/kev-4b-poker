#!/bin/bash
# Kev-4B on PokerBench: setup -> zero-shot baseline -> pilot (throughput) -> first half (275,020 spots) with checkpoints every 50k -> test eval.
set -u; cd /workspace/poker; export PATH=$HOME/.local/bin:$PATH; ts() { date -u +%FT%TZ; }
BATCH=${BATCH:-4}; ACCUM=${ACCUM:-2}; CKPT=${CKPT:-1}; SKIP_BASELINE=${SKIP_BASELINE:-0}
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from jaredpalmer/kev-4b --epochs 1 --lr 2e-5 --batch $BATCH --accum $ACCUM --dtype bf16 --weights_dtype bf16 --checkpointing $CKPT --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 42"
echo "$(ts) STAGE setup"
if [ ! -d kev ]; then git clone -q https://github.com/jaredpalmer/kev.git && (cd kev && git checkout -q 7405b72); fi
cd kev && python3 /workspace/poker/src/patch_kev_train.py kev/train.py && (curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; uv sync 2>&1 | tail -1; uv pip install --no-cache flash-linear-attention 2>&1 | tail -1; uv cache clean >/dev/null 2>&1)
echo "$(ts) STAGE baseline"
if [ "$SKIP_BASELINE" = "1" ] && [ -f /workspace/poker/results/before_summary.json ]; then echo "baseline copied from previous pod"; else uv run python /workspace/poker/src/eval_poker.py --run jaredpalmer/kev-4b --tag before > /workspace/poker/results/before.log 2>&1; fi
echo "$(ts) STAGE pilot"
rm -rf /workspace/poker/runs/pilot; uv run $KEV --data /workspace/poker/data/train_all.jsonl --stop_after 4000 --out /workspace/poker/runs/pilot > /workspace/poker/runs/pilot.log 2>&1
grep -E "s/rec|stop_after" /workspace/poker/runs/pilot.log | tail -2; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
if ! grep -q "stop_after reached" /workspace/poker/runs/pilot.log; then
  echo "$(ts) pilot failed at batch $BATCH / checkpointing $CKPT (likely out of memory); falling back to batch 4, accum 2, checkpointing on"
  BATCH=4; ACCUM=2; CKPT=1; KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from jaredpalmer/kev-4b --epochs 1 --lr 2e-5 --batch $BATCH --accum $ACCUM --dtype bf16 --weights_dtype bf16 --checkpointing $CKPT --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 42"
  rm -rf /workspace/poker/runs/pilot; uv run $KEV --data /workspace/poker/data/train_all.jsonl --stop_after 4000 --out /workspace/poker/runs/pilot > /workspace/poker/runs/pilot.log 2>&1
  grep -E "s/rec|stop_after" /workspace/poker/runs/pilot.log | tail -2
fi
echo "$(ts) STAGE half"
rm -rf /workspace/poker/runs/kev4b-half; uv run $KEV --data /workspace/poker/data/train_all.jsonl --stop_after 275020 --save_every 50000 --eval_data /workspace/poker/data/val_2k.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-half > /workspace/poker/runs/kev4b-half.log 2>&1
echo "$(ts) STAGE eval_half"
uv run python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-half --tag after_half > /workspace/poker/results/after_half.log 2>&1
echo "$(ts) HALF_DONE"
