# kev-4b-poker

A 4-billion-parameter decision model for No-Limit Texas Hold'em: 6-max cash, short stacks and Spin & Go, before and after the flop. Give it a
spot and the legal options and it returns a probability for each option in one forward pass, so it can never choose an illegal move.

**Weights and model card: [vitaminwater333/kev-4b-poker](https://huggingface.co/vitaminwater333/kev-4b-poker)**

| Test | Exact match with the solver or chart |
|---|---|
| 6-max push/fold charts, under 15 bb | **98.2%** |
| 6-max raise/re-shove charts, 12–40 bb | **97.2%** |
| Spin & Go charts, 3-handed and heads-up | **97.0%** |
| PokerBench pre-flop (paper's Llama-3-8B: 80.1%) | **92.7%** |
| PokerBench post-flop (paper's Llama-3-8B: 76.5%) | **86.7%** |

- The only public PokerBench-level model we know of that also plays short stacks.
- In simulated 6-max games it won 12.7 ± 5.1 bb/100 with mixed 15–350 bb stacks and 6.8 ± 7.1 bb/100 at 100 bb (± one standard error).
- To our knowledge, it and its sibling are the first public poker models built on [Kev](https://github.com/jaredpalmer/kev).

It continues from [kev-4b-pokerbench](https://github.com/vitaminwater333/kev-4b-pokerbench), which scores higher on PokerBench post-flop (88.1%) but cannot play short stacks.
[REPORT.md](REPORT.md) has the full study, including how both compare with every other PokerBench model we found (section 4.4).

## Quick start

```bash
git clone https://github.com/jaredpalmer/kev && cd kev && git checkout 7405b72 && uv sync
uv run python /path/to/kev-4b-poker/examples/quickstart.py --model vitaminwater333/kev-4b-poker
```

It needs a CUDA GPU with about 10 GB free. The base model (Qwen3.5-4B-Base, about 8 GB) downloads on first use.

## What's here

```
REPORT.md        the seven training stages, every test, simulated play, comparisons, limitations
EVALS.md         how to run every evaluation and what to expect
examples/        quickstart.py
src/             data conversion, training scripts for every stage, evaluation (eval_poker.py)
charts/          push/fold and raise/re-shove chart solvers, and the solved charts as JSON
postflop/        short-stack post-flop spots; solver_cli/ is AGPL-3.0 (see its README)
arena/ duel/     6-max hand runner and duplicate-dealt matches between checkpoints
spin/            Spin & Go simulator
data/            chart and solver test sets (PokerBench data is not included)
results/ logs/   scores for every checkpoint, and the step-by-step record
```

## Training it yourself

The scripts ran on rented GPUs with the project at `/workspace/poker`; adjust those paths. Clone Kev, apply `src/patch_kev_train.py`, download
[PokerBench](https://huggingface.co/datasets/RZ412/PokerBench) and convert it with `src/make_poker.py`. The stages are `run_poker.sh`,
`run_second_half.sh`, `run_spin_ft.sh`, then `run_merged_ft.sh` to `run_merged4_ft.sh`: about 37 GPU-hours in all. The dashboards in `duel/`
and `spin/` need a `DASH_TOKEN` environment variable.

## Limits

No-Limit Hold'em with 6 players or fewer only. It plays a fixed strategy, and the charts maximise chips, so they suit cash games and
winner-take-all Spin & Go but not tournaments that pay several places. It is for study and research: many poker sites ban real-time help.

## Licence

Apache-2.0, except `postflop/solver_cli/`, which is AGPL-3.0. Credits are in `NOTICE`.
