# kev-4b-poker

**Solver-grade No-Limit Hold'em in a 4B model. 98% on push/fold. 97% on Spin & Go. Far ahead of GPT-4. Never an illegal move.**

One small open model that covers 6-max cash, short stacks and Spin & Go, before and after the flop. Give it a spot and the legal options and it
scores every option in a single forward pass. No text generation, no parsing, no made-up moves.

**Weights and model card: [vitaminwater333/kev-4b-poker](https://huggingface.co/vitaminwater333/kev-4b-poker)**

| Test | **kev-4b-poker (4B)** | Llama-3-8B, fine-tuned (PokerBench paper) | GPT-4, untuned (PokerBench paper) |
|---|---|---|---|
| 6-max push/fold charts, under 15 bb | **98.2%** | – | – |
| 6-max raise/re-shove charts, 12–40 bb | **97.2%** | – | – |
| Spin & Go charts, 3-handed and heads-up | **97.0%** | – | – |
| PokerBench pre-flop | **92.7%** | 80.1% | 55.0% |
| PokerBench post-flop | **86.7%** | 76.5% | 52.2% |

Exact match: the model's top choice is the solver's or chart's exact move, bet size included.

- **Beats the PokerBench paper's best model by 10 to 13 points at half its size**, and GPT-4 by more than 34.
- **One model, the whole short-stack game.** The only public PokerBench-level model we know of that also plays push/fold, raise/re-shove and Spin & Go.
- **A first.** To our knowledge, it and its sibling are the first public poker models built on [Kev](https://github.com/jaredpalmer/kev).
- **Beat the bots.** It won 12.7 ± 5.1 bb/100 over 8,952 simulated 6-max hands with mixed 15–350 bb stacks, and 6.8 ± 7.1 bb/100 over 9,000 hands at
  100 bb (± one standard error). The opponents were weakened copies of its sibling model and a rule-based bot, not people.
- **Built for about 37 GPU-hours** on rented consumer cards.
- **Wide open.** Weights, training code, chart solvers, solved charts, test sets and the full experiment log.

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
