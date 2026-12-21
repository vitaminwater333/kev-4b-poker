#!/bin/bash
# Second half of Kev-4B on PokerBench: resume the 1-epoch schedule from the halfway checkpoint (records 275,020 -> 550,040).
# Same recipe as the first half (batch 8, accum 1, lr 2e-5, seed 42) so the schedule is continuous; checkpoint every 50k with val.
set -u; cd /workspace/poker; export PATH=$HOME/.local/bin:$PATH; ts() { date -u +%FT%TZ; }
echo "$(ts) STAGE setup"
if [ ! -d kev ]; then git clone -q https://github.com/jaredpalmer/kev.git && (cd kev && git checkout -q 7405b72); fi
source /venv/main/bin/activate
cd kev && python3 /workspace/poker/src/patch_kev_train.py kev/train.py
uv pip install --no-deps -e . 2>&1 | tail -1
uv pip install "transformers>=5.17,<6" "peft>=0.21" "accelerate>=1.15" "datasets>=3" "pydantic>=2.9" "scikit-learn>=1.9" "numpy>=2" flash-linear-attention 2>&1 | tail -1
uv cache clean >/dev/null 2>&1; df -h / | tail -1
python -c "import torch, transformers, peft, fla; print('env torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), '| transformers', transformers.__version__, '| fla', fla.__version__)"
KEV="python -m kev.train --base Qwen/Qwen3.5-4B-Base --base_revision 1001bb4d826a52d1f399e183466143f4da7b741b --init_from /workspace/poker/runs/kev4b-half --epochs 1 --lr 2e-5 --batch 8 --accum 1 --dtype bf16 --weights_dtype bf16 --checkpointing 0 --device cuda --p_none 0 --p_none_distract 0 --p_distract 0 --seed 42 --data /workspace/poker/data/train_all.jsonl --start_at 275020"
echo "$(ts) STAGE pilot"
rm -rf /workspace/poker/runs/pilot2; $KEV --stop_after 277020 --out /workspace/poker/runs/pilot2 > /workspace/poker/runs/pilot2.log 2>&1
grep -E "resume|s/rec|stop_after|Error|error" /workspace/poker/runs/pilot2.log | tail -3; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
if ! grep -q "stop_after reached" /workspace/poker/runs/pilot2.log; then echo "$(ts) PILOT_FAILED"; exit 1; fi
echo "$(ts) STAGE second"
rm -rf /workspace/poker/runs/kev4b-full; $KEV --save_every 50000 --eval_data /workspace/poker/data/val_2k.jsonl --eval_n 2000 --out /workspace/poker/runs/kev4b-full > /workspace/poker/runs/kev4b-full.log 2>&1
echo "$(ts) STAGE final"
python /workspace/poker/src/eval_poker.py --run /workspace/poker/runs/kev4b-full --tag after_full > /workspace/poker/results/after_full.log 2>&1
echo "$(ts) FULL_DONE"
