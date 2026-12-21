# Running the evaluations

The script reads fixed test files, writes one predictions file per test plus a summary JSON, and prints the scores. Defaults point at
this repo's `data/` and `results/` folders; `--data_dir` and `--out` override them. `--n N` runs only the first N items, for a quick check.

## Accuracy

Run inside the Kev repo (`uv sync` there first), or set `KEV_DIR` to it:

```bash
uv run python /path/to/kev-4b-poker/src/eval_poker.py --run vitaminwater333/kev-4b-poker --tag merged4 --splits 6max,spin,rj6,postflopshort
```

| Split | File | Items | Labels |
|---|---|---|---|
| `6max` | `data/test_6max.jsonl` | 2,000 | 6-max push/fold chart, under 15 bb (the chart's main play) |
| `spin` | `data/test_spin.jsonl` | 2,000 | 3-handed and heads-up Spin & Go charts |
| `rj6` | `data/test_rj6.jsonl` | 2,000 | 6-max raise/re-shove/fold chart, 12–40 bb |
| `postflopshort` | `data/test_postflopshort.jsonl` | 4,130 | short-stack flop and turn spots from postflop-solver |
| `preflop`, `postflop` | build them yourself (below) | 1,000 / 10,000 | PokerBench test sets |

PokerBench's data is not redistributed here. To build its test files, download
`preflop_1k_test_set_game_scenario_information.csv` and `postflop_10k_test_set_game_scenario_information.csv` from
[RZ412/PokerBench](https://huggingface.co/datasets/RZ412/PokerBench), then:

```bash
python src/make_poker.py --csv preflop_1k_test_set_game_scenario_information.csv  --out data/test_preflop.jsonl
python src/make_poker.py --csv postflop_10k_test_set_game_scenario_information.csv --out data/test_postflop.jsonl
```

The stack-aware variants used for the later checkpoints (`preflopnew`, `postflopnew`) are the same spots with the instruction rewritten to
state the 100 bb stack; see `src/make_merged_data.py` for the exact text.

Metrics: **exact match** (top option equals the label, including bet size) and **action accuracy** (same action type: fold, check, call,
bet or raise), overall and by street. Expected scores for kev-4b-poker are in its `eval.json` on Hugging Face and in
`REPORT.md` section 4.

## Simulated play

`duel/duel.py` (6-max duplicate matches) and `spin/spin.py` (Spin & Go) need the models served over HTTP with `kev.serve`
(see `src/serve_model.sh`); the opponents are the same models sampled with a temperature. Results from the study:
`results/duplicate_matches.json` and `REPORT.md` section 4.3.
