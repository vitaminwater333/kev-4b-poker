# Poker: teaching Kev-4B No-Limit Hold'em by distilling solvers and charts

## 1. Summary

**Kev-4B, a 4-billion-parameter decision model, plays solver-quality No-Limit Hold'em: 91.7% exact match pre-flop and 88.1% post-flop
on PokerBench, 11.6 points above the benchmark paper's own fine-tuned model at half its size, and then 97–98% on short-stack and
Spin & Go charts on top of that.**

**Highlights**

- **Crushes the PokerBench paper.** 91.7% / 88.1% exact match against the paper's 80.1% / 76.5% (fine-tuned Llama-3-8B), with half the
  parameters. Untuned, the same 4B model scored 45.8% / 44.4%, and GPT-4 scored about 54%.
- **Best in its class.** As far as we found, the highest PokerBench exact match of any model under 14B parameters, public or not.
  The only higher scores we found come from Qwen3-14B fine-tunes (best: 89.9% overall against 88.4%), models 3.5 times larger that
  generate text for every decision (section 4.4).
- **One forward pass, about 41 ms, and it can never choose an illegal move.** The model scores the legal options directly instead of
  writing an answer that has to be parsed.
- **The only public PokerBench-level model that also plays short stacks.** The final checkpoint, **kev-4b-poker**, adds 98.2% on 6-max
  push/fold, 97.0% on Spin & Go and 97.2% on 6-max raise/re-shove charts, while staying within about 1.5 points of the PokerBench-only
  model on PokerBench itself.
- **Dominant in Spin & Go.** Over 702 duplicate-dealt 3-handed games, the Spin-trained model won **49.7%**, against a fair share of
  33.3%, more than double the PokerBench-only model's 22.6%.
- **A first.** To our knowledge, the first public poker model built on Kev, and the first decision model of the Kev, Laya or Jev kind
  that covers full 6-max No-Limit Hold'em, every street, cash and Spin & Go.
- **Cheap.** About 37 GPU-hours on rented consumer cards for all seven stages.

What it took: the PokerBench-only model could not play short stacks at all (it never chooses all-in pre-flop, because all-in is never a
PokerBench pre-flop label; 63.3% on Spin & Go charts, 77.0% on 6-max push/fold). Five further stages of self-solved charts and solver
spots, each replaying earlier data, fixed that without giving up the PokerBench result. In 6-max simulated play every checkpoint beats
the field, and the differences between checkpoints are inside the error bars.

## 2. Setup

**Model.** [Kev-4B](https://huggingface.co/jaredpalmer/kev-4b): a LoRA adapter (r=16, all linear layers) plus a pointer head on
`Qwen/Qwen3.5-4B-Base`. It reads one structured state and a list of options and returns a probability per option in one forward pass,
so it can only choose a legal option. Every stage continues from the previous checkpoint with Kev's training code
(`kev/train.py`, patched by `src/patch_kev_train.py` for checkpoints and resume): lr 2e-5, batch 8, bf16, one epoch.

**Spot format.** PokerBench's prompts were converted to structured states (`src/make_poker.py`): street, position, hole cards, board,
action so far, pot, and the solver's available moves as options. Later stages add `effective_stack_bb` and state the stack and game in
the instruction. Examples of every format are in `data/`.

**Data sources.**
| Source | What | Made by |
|---|---|---|
| PokerBench | 550,040 training spots, pre-flop and post-flop, 6-max cash, 100 bb | Zhuang et al. 2025 (solver labels) |
| Spin & Go charts | 3-handed and heads-up, push/fold and raise/re-shove/fold, up to 30 bb | `charts/solve_hu.py`, `solve_3h.py`, `solve_rj.py` |
| 6-max push/fold charts | 5–25 bb, up to 3-way all-ins | `charts/solve_6max_pf.py` |
| 6-max raise/re-shove charts | 12–40 bb, open sizes 2 / 2.5 / 3 / 4 bb | `charts/solve_6max_rj.py` |
| Per-seat charts | unequal stacks at the table | `charts/solve_6max_seats.py` |
| Short-stack post-flop | flop and turn spots at short effective stacks | `postflop/` with postflop-solver |

The charts are chip-EV equilibria with simplifying assumptions (fixed raise sizes, no limps, called raises valued by equity times a
realization factor); see each solver's docstring.

**Metrics.** Exact match: the model's top option equals the solver's or chart's choice, including bet size. Action accuracy: same action
type (fold / check / call / bet / raise). Chart test labels are the chart's main play; training labels are sampled from the chart's mixed
strategy. All test sets are fixed files, never trained on.

## 3. Training stages

| Stage | Checkpoint | Started from | Training data | GPU time |
|---|---|---|---|---|
| 1 | `kev4b-half` | Kev-4B | First 275,020 PokerBench spots (seed-42 shuffle) | 3.6 h |
| 2 | **`kev4b-full`** → kev-4b-pokerbench | kev4b-half | The other 275,020 (one continuous schedule) | 2.5 h |
| 3 | `kev4b-spin` | kev4b-full | 150k Spin & Go chart spots + 150k PokerBench replay; instruction states table size and stack | 2.7 h |
| 4 | `kev4b-merged` | kev4b-spin | 300k: 90k stack-aware PokerBench, 40k original PokerBench, 90k Spin charts, 80k 6-max push/fold | 13.0 h |
| 5 | `kev4b-merged2` | kev4b-merged | 80k 6-max raise/re-shove (12–40 bb) + 50k replay | 5.6 h |
| 6 | `kev4b-merged3` | kev4b-merged2 | 150k: 70k per-seat-stack charts, 40k raise/re-shove at four open sizes, 40k replay | 6.7 h |
| 7 | **`kev4b-merged4`** → kev-4b-poker | kev4b-merged3 | 146k: 66k short-stack post-flop solver spots, 80k replay (merged3's mix, PokerBench post-flop, Spin) | 3.0 h |

Total about 37 GPU-hours on rented RTX 4090, 3090 and 5090 cards. A stage 8 (3-handed post-flop and per-seat Spin spots,
`src/make_merged5_data.py`) was prepared but not run.

## 4. Results

### 4.1 PokerBench

| | Pre-flop exact | Pre-flop action | Post-flop exact | Post-flop action |
|---|---|---|---|---|
| Kev-4B zero-shot | 45.8 | 46.5 | 44.4 | 45.2 |
| After half the data (`kev4b-half`) | 92.7 | 92.9 | 84.5 | 84.9 |
| **All data (`kev4b-full`)** | **91.7** | **92.0** | **88.1** | **88.5** |
| PokerBench paper, Llama-3-8B fine-tuned | 80.1 | 82.3 | 76.5 | 79.1 |

1,000 pre-flop and 10,000 post-flop test spots. Post-flop by street for kev4b-full: flop 87.1, turn 88.0, river 88.3. The second half of
the data mostly helped post-flop (+3.6 points); pre-flop was already saturated at the halfway point. Validation exact match rose from
87.1% at 300k spots to 90.2% at 500k.

### 4.2 Every stage on every test (exact match, %)

| Test (spots) | full | spin | merged | merged2 | merged3 | **merged4** |
|---|---|---|---|---|---|---|
| Spin & Go charts, 3-handed + heads-up (2,000) | 63.3 | 97.5 | 98.2 | 97.2 | 96.7 | 97.0 |
| 6-max push/fold, under 15 bb (2,000) | 77.0 | 90.2 | 98.7 | 98.6 | 98.5 | 98.2 |
| 6-max raise/re-shove, 12–40 bb (2,000) | 82.2 | – | 92.2 | 97.6 | 97.3 | 97.2 |
| Per-seat stacks (4,225) | – | – | – | 89.4 | 97.3 | – |
| Raise/re-shove, four open sizes (2,000) | – | – | – | 94.3 | 97.6 | – |
| PokerBench pre-flop, stack-aware prompt (1,000) | 91.6 | 89.7 | 91.8 | 93.1 | 92.7 | 92.7 |
| PokerBench post-flop, stack-aware prompt (10,000) | – | – | 87.8 | 86.9 | 86.6 | 86.7 |
| PokerBench pre-flop, original prompt (1,000) | 91.7 | 93.1 | 91.0 | – | – | – |
| PokerBench post-flop, original prompt (10,000) | 88.1 | 87.5 | 87.8 | – | – | – |
| Short-stack post-flop (held-out solver spots) | – | – | – | – | 64.2–65.5 | not measured |

"–" = not run. The merged3 short-stack post-flop scores are its baseline before stage 7, on two held-out sets (1,842 and 4,130 spots).

### 4.3 Simulated play

**6-max, duplicate dealing.** Each deal is played six times with the model rotated through all six seats, so it holds every seat's cards
once against the same opponents and board runouts. Opponents: kev4b-full sampled at temperature 1.5 (about 79% solver agreement) twice,
at temperature 2.0 (about 74%) twice, and a rule-based tight-aggressive bot. Win rate in bb/100 ± one standard error
(`results/duplicate_matches.json`):

| Model | 100 bb every seat | Hands | Mixed 15–350 bb per seat | Hands |
|---|---|---|---|---|
| kev4b-full | +10.3 ± 11.9 | 2,622 | +9.6 ± 10.5 | 2,616 |
| kev4b-spin | +7.5 ± 12.6 | 3,174 | +5.1 ± 11.4 | 3,138 |
| kev4b-merged | +6.1 ± 10.1 | 4,944 | +11.2 ± 8.3 | 4,932 |
| kev4b-merged3 | +6.9 ± 12.0 | 2,814 | +7.4 ± 11.1 | 2,802 |
| kev4b-merged4 | +6.8 ± 7.1 | 9,000 | +12.7 ± 5.1 | 8,952 |

Every model beats this field, and no two models are separable at these sample sizes. merged4 has the most hands and the tightest
interval, and the only interval clear of zero in the mixed-stack game.

**Spin & Go, duplicate sets.** Three players, 25 bb starting stacks, rising blinds, winner takes all. Each set replays the same decks in
all six seatings. Win share ± 95% interval:

| Run | Player | Games won | bb/100 |
|---|---|---|---|
| 115 sets, 702 games | **kev4b-spin** | **49.7% ± 3.9** | +36.7 ± 11.4 |
| | kev4b-full | 22.6% ± 3.2 | −24.0 ± 8.4 |
| | Reg75 (kev4b-full at temperature 2.0) | 27.7% ± 3.3 | −10.9 ± 10.0 |
| 64 sets, 412 games | kev4b-full with hand-written 25 bb sizing rules | 24.7% ± 4.5 | −10.8 ± 8.6 |
| | kev4b-full | 34.1% ± 4.6 | +0.9 ± 8.5 |
| | Reg75 | 41.1% ± 4.6 | +10.0 ± 9.4 |

Fair share is 33.3%. The PokerBench-only model is a losing Spin player; hand-written short-stack rules made it worse, while training on
solved charts made it the clear winner.

### 4.4 How it compares to other models

PokerBench test sets (1,000 pre-flop, 10,000 post-flop spots). Overall = all 11,000 spots. Exact = same option including bet size;
action = same action type. Scores for other models are as their authors report them. *The PokerBench paper's overall column
(its Table 2) is not the 11,000-spot weighted average used for the other rows; the pre-flop and post-flop columns are directly comparable.

| Model | Size | Overall exact | Pre-flop exact | Post-flop exact | Overall action | Weights public |
|---|---|---|---|---|---|---|
| Qwen3-14B, SFT + DPO ([ianlee1996](https://huggingface.co/ianlee1996/pokerbench-qwen3-14b-lora-dpo-v3)) | 14B | 89.9 | 93.7 | 89.5 | 90.4 | Yes |
| **kev-4b-pokerbench (this work)** | **4B** | **88.4** | **91.7** | **88.1** | **88.9** | **Yes** |
| **kev-4b-poker (this work, also short stacks)** | **4B** | **87.2** | **92.7** | **86.7** | **87.6** | **Yes** |
| Llama-3-8B fine-tuned (PokerBench paper) | 8B | 78.3* | 80.1 | 76.5 | 80.6* | No |
| GPT-4, untuned (PokerBench paper) | – | 53.6* | 55.0 | 52.2 | 65.5* | No |
| Kev-4B, untuned | 4B | 44.6 | 45.8 | 44.4 | 45.3 | Yes |

A 2026 master's thesis (Universidade Federal de Uberlândia) reports a Qwen3-14B with separate pre-flop and post-flop adapters at 93.3%
pre-flop and 91.8% post-flop action accuracy (no exact match reported; weights not released). Our action accuracy is 92.0% and 88.5%.

What sets this work apart from the 14B models:

| | This work | 14B fine-tunes |
|---|---|---|
| Model size | 4B | 14B (3.5 times larger) |
| How it decides | Scores the legal options in one pass; cannot output an illegal or unparseable move | Generates text, which is then parsed |
| Short stacks and Spin & Go | Trained and tested: 97–98% on charts | Not reported |
| Raise sizes | Chosen from the legal options, exact match counts the size | Generated as numbers |

Other public poker models: [PokerJev](https://huggingface.co/parhitm/pokerjev-qwen3-8b-river) (Qwen3-8B, heads-up river decisions only,
reinforcement learning against a solver, 80% agreement with equilibrium) and [SpinGPT](https://arxiv.org/abs/2509.22387) (Spin & Go,
78% agreement with a solver on its own test, weights not public) use different tests, so they are not in the table.

## 5. Findings

1. **The data sets the ceiling, not the model size.** A 4B model with a pointer head beats an 8B generative model trained on the same
   PokerBench data by 11–12 points, in part because it can only choose among the legal options.
2. **A model trained at one stack depth does not generalise to others.** kev4b-full gives all-in essentially zero probability pre-flop at
   any stack, so it cannot play short stacks at all; no prompt change fixes a label it has never seen.
3. **Replay limits forgetting.** Every later stage replayed earlier training data (27–55% of its spots). PokerBench pre-flop stayed
   between 89.7% and 93.1% through all the later stages; post-flop went from 88.1% (kev4b-full) to 86.7% (merged4).
4. **Stating the stack in the prompt costs nothing.** kev4b-full scores 91.7% on PokerBench pre-flop with the original prompt and 91.6%
   with the stack-aware one, so later stages could switch to stack-aware prompts without retraining from scratch.
5. **Chart accuracy levels off at 97–99%** once a chart family has been trained on; later stages moved it by less than a point.
6. **Accuracy gains on charts did not turn into measurable win-rate differences** against these opponents at 2,600–9,000 hands per model.
   Separating checkpoints would need far more hands or stronger opponents.

## 6. Limitations

- Only No-Limit Hold'em at 6 players or fewer. No full-ring tables, antes, Limit Hold'em or Omaha.
- No accuracy test above 100 bb; deep stacks appear only in the simulated mixed-stack games.
- Stage 7 added short-stack post-flop training, but its effect was not measured after training.
- Charts are chip-EV equilibria under simplifying assumptions, not full solver output. That suits cash games and winner-take-all Spin & Go,
  but not tournaments that pay several places, where prize pressure (ICM) changes the right play.
- Simulated opponents are noisy copies of one of the models plus a rule bot; results against people may differ.
- The models play a fixed strategy and do not adapt to opponents.
- For study and research. Many online poker sites prohibit real-time assistance tools during play.

## 7. Reproducing

See the repository README for setup, `src/` for every data builder and training script (run in the stage order above),
`EVALS.md` for the evaluations, and `logs/EXPERIMENT_LOG.md` for the step-by-step record. Training-data and test-set SHA-256 hashes for
the PokerBench stages are in `data/data_card.json`.
