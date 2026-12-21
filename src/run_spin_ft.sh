#!/bin/bash
# Short-stack fine-tune: kev4b-full + 150k chart spots + 150k PokerBench replay -> runs/kev4b-spin, then evals.
set -u; cd /workspace/poker; ts() { date -u +%FT%TZ; }
echo "$(ts) STAGE setup"
if [ ! -d kev ]; then git clone -q https://github.com/jaredpalmer/kev.git && (cd kev && git checkout -q 7405b72); fi
source /venv/main/bin/activate
cd kev && python3 /workspace/poker/src/patch_kev_train.py kev/train.py
uv pip install --no-deps -e . 2>&1 | tail -1
uv pip install "transformers>=5.17,<6" "peft>=0.21" "accelerate>=1.15" "datasets>=3" "pydantic>=2.9" "scikit-learn>=1.9" "numpy>=2" flash-linear-attention fastapi uvicorn typesafe-sdk 2>&1 | tail -1
cd /workspace/poker/kev
echo "$(ts) STAGE baseline_spin"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-full --tag full --splits spin > /workspace/poker/results/full_spin.log 2>&1; tail -2 /workspace/poker/results/full_spin.log
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-full --epochs 1 --lr 2e-5 --dtype bf16 --weights_dtype bf16 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 43 --data /workspace/poker/data/spin_mix_train.jsonl --save_every 50000 --eval_data /workspace/poker/data/spin_mix_val.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-spin"
echo "$(ts) STAGE train"
$KEV --batch 8 --accum 1 --checkpointing 0 > /workspace/poker/runs/kev4b-spin.log 2>&1
if [ ! -f /workspace/poker/runs/kev4b-spin/adapter_model.safetensors ]; then
  echo "$(ts) batch 8 failed, retrying at batch 4 / accum 2 / checkpointing"; tail -5 /workspace/poker/runs/kev4b-spin.log
  rm -rf /workspace/poker/runs/kev4b-spin; $KEV --batch 4 --accum 2 --checkpointing 1 > /workspace/poker/runs/kev4b-spin.log 2>&1
fi
[ -f /workspace/poker/runs/kev4b-spin/adapter_model.safetensors ] || { echo "$(ts) TRAIN_FAILED"; exit 1; }
echo "$(ts) STAGE eval"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-spin --tag spin --splits spin,preflop,postflop > /workspace/poker/results/spin_eval.log 2>&1; tail -4 /workspace/poker/results/spin_eval.log
echo "$(ts) SPIN_DONE"
