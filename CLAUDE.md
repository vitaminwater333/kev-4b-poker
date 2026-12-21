# Working in this repository

Research code and results for kev-4b-poker: Kev-4B trained on PokerBench, then on short-stack charts and solver spots. Weights live on Hugging Face (https://huggingface.co/vitaminwater333/kev-4b-poker), not here. Start with README.md, then REPORT.md.

## Layout
- `src/eval_poker.py`: the evaluation harness. It is portable (relative defaults, `--data_dir`, `--out`, `--device`, `KEV_DIR`). Everything
  else in `src/` is the original training pipeline and assumes the project lives at `/workspace/poker`.
- `data/`: fixed test sets. Never train on them and never edit them.
- `charts/`: chart solvers and their JSON output. `postflop/solver_cli/` is AGPL-3.0; keep it separate from the Apache-2.0 code.
- `arena/`, `duel/`, `spin/`: simulated play.
- `results/`: results as produced. Add new files; do not rewrite old ones.
- `logs/EXPERIMENT_LOG.md`: append-only, one dated line per step, UTC timestamps.
- `examples/quickstart.py`: one decision before the flop and one after it.

## Commands
- Eval (inside the Kev repo or with KEV_DIR set): `uv run python src/eval_poker.py --run vitaminwater333/kev-4b-poker --tag <name> --splits 6max,spin,rj6`
- Quick check: add `--n 5`. Details and expected scores: EVALS.md.

## Rules
- Kev's `LocalPredictor` needs a `label` and a `src` on every question, even for plain prediction. They do not affect the output.
- Report exact match and action accuracy on the fixed test sets, next to the previous best, before claiming an improvement.
- New training data must come from training splits or freshly solved spots, de-duplicated against the test sets.
- Do not commit model weights, PokerBench data or anything converted from it, keys or tokens, or GPU host addresses.
- Simulated-play results need duplicate dealing and an error bar; differences inside one standard error are not results.
