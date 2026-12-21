# Experiment log (append-only)
2026-09-23T17:39:40Z poker phase0 start: dataset RZ412/PokerBench (Apache-2.0), ~720 MB, 60k+500k train / 1k+10k test
- 2026-09-23T17:42:15Z Data built by src/make_poker.py (0 labels outside options): fixed tests = PokerBench test sets (preflop 1,000; postflop 10,000, SHA-256 prefixes 976a525a / b8a7d92e); train/val: preflop 60,040/3,160; postflop 490,000/10,000 (seed 42). State = structured fields (street, position, cards, board, action lines, pot); options = available_moves strings; label = correct_decision.
- 2026-09-23T19:36:59Z Project folder renamed to .. Plan agreed: Kev-4B (delta from jaredpalmer/kev-4b) on HALF of the 550k spots (seed-42 shuffle of preflop+postflop train), 1-epoch schedule planned for the full set with checkpoints + val eval every 50k spots; decision point at halfway; zero-shot 4B baseline on both fixed test sets first. Dashboard on VPS :9008.
- 2026-09-23T19:38:58Z Pod pipeline prepared: src/run_poker.sh (setup -> zero-shot Kev-4B baseline -> 4k pilot -> half run with ckpt+val every 50k -> eval), src/eval_poker.py, src/patch_kev_train.py, src/status_poker.py. Data: train_all.jsonl 550,040 (half 275,020), val_2k, fixed tests.
- 2026-09-23T19:41:47Z Poker dashboard live on VPS :9008 (dashboard/server.py, polls ssh alias 'poker'); launcher src/launch_pod.sh <ip> <port> ready.
- 2026-09-23T20:06:23Z Pod innocent_beige_elk (RTX 4090, <gpu-host>, alias poker) launched: data copied (train_all 332 MB), kev 7405b72 cloned + patched, fla installed; orchestrator running (setup 20:02Z, baseline 20:04Z).
- 2026-09-23T20:30:07Z Zero-shot Kev-4B baseline (4090): preflop exact 0.458 / action 0.465; postflop exact 0.444 / action 0.452 (Flop 0.288, Turn 0.445, River 0.463); latency 56 ms. Pilot throughput 0.165 s/spot (6.1 spots/s) at batch 4, accum 2, checkpointing on, GPU 41% busy -> half run ~12.5 h on the 4090. Decision: migrate to a cheaper/faster 5090 listing; baseline results copied to VPS.
- 2026-09-23T20:39:16Z Fix: trainer patch was applied twice on relaunch (duplicate argparse options); patch made idempotent, train.py restored + patched once, relaunched (batch 8 / no ckpt pilot with fallback).
- 2026-09-23T20:47:11Z Pilot at batch 8 / accum 1 / no checkpointing on the 4090: 0.044 s/spot (22.7 spots/s), 23.3 GB of 24.5 GB used. Half run (275,020 spots) launched with these settings; ETA ~3.4 h + ~8 min data prep; checkpoints + val every 50k.
- 2026-09-24T00:03:21Z USER DECISION: stop after the first half (275,020 spots); no second half. Checkpoint curve so far: 50k 76.55%, 100k 81.15%, 150k 83.0%, 200k 85.8% (val exact match). Queued src/score_ckpts.sh to score every checkpoint per street on GPU after HALF_DONE.
- 2026-09-24T00:43:14Z HALF_DONE. Kev-4B after 275,020 spots (first half, batch 8, lr 2e-5, 1-epoch schedule sized for 550k), fixed TEST sets:
  PRE-FLOP (1,000): exact 92.7%, action 92.9%  | paper Llama-3-8B: 80.1 / 82.3
  POST-FLOP (10,000): exact 84.5%, action 84.9% | paper Llama-3-8B: 76.5 / 79.1 | by street: Flop 83.0, Turn 84.3, River 84.9
  Baseline (zero-shot): pre 45.8 / post 44.4. Latency 87-99 ms (fp32 exact path, 4090).
  Validation curve (2k mixed): 50k 76.55, 100k 81.15, 150k 83.0, 200k 85.8, 250k 86.05.
  Second half NOT run (user decision: only on explicit instruction). Halfway checkpoint = runs/kev4b-half (resumable with --start_at 275020).
- 2026-09-24T01:05Z Per-checkpoint split (val 2k, GPU): 50k pre 88.1 / post 72.6; 100k 89.5 / 78.6; 150k 89.3 / 81.1; 200k 91.3 / 84.0; 250k 92.9 / 83.9. All artifacts on VPS: runs/kev4b-half (889 MB, halfway checkpoint + ckpt-50000..250000), results/ (before, after_half, ckpt/), logs/. Pod may be stopped. Second half only on explicit user instruction.
- 2026-09-24T02:50:13Z Spot trainer built: table/server.py on VPS :9009 (deals PokerBench test spots, scores you vs model vs GTO, custom spot builder); model served from the pod by src/serve_model.sh (kev.serve :8009) through src/tunnel.sh on the VPS.
- 2026-09-24T02:53:15Z Model serving live: kev.serve on pod :8009 (runs/kev4b-half, bf16), SSH tunnel from VPS (src/tunnel.sh), spot trainer :9009 shows model online.
- 2026-09-24T04:48:14Z Spot trainer (:9009) and model tunnel stopped at user request; files kept in table/. Dashboards :9007 and :9008 still up.
- 2026-09-24T04:49:46Z Poker dashboard (:9008) stopped at user request; files and last_state.json kept in dashboard/.
2026-09-24T04:55:22Z serving launched on <gpu-host>
- 2026-09-24T05:03:22Z Serving live on pod atomic_amaranth_pheasant (RTX 2000 Ada, <gpu-host>): kev.serve :8009, tunnel, spot trainer :9009 online.
- 2026-09-24T05:15:12Z ARENA built: arena/engine.py (PokerKit 6-max, PokerBench-style spots + option menus: pre-flop opens 2.0/2.3/3.0bb, 3-bet 3x IP / 4x OOP, 4-bet 2.3x, all-in; post-flop bet 75% pot (+125% on the turn), raise to 1.5x pot), agents.py (random, calling station, TAG rule bot, ModelAgent via :8009), run.py (duplicate dealing: 6 rotations per deal, bb/100 with 95% CI, VPIP/PFR/WSD, per-opponent ledger), server.py + index.html on :9010 (live replay, decision probabilities, net curve, ledger, controls). First match: 150 deals vs tag,tag,tag,station,random started.
- 2026-09-24T05:22:26Z Spot trainer (:9009) stopped at user request; arena (:9010) and model tunnel stay up.
- 2026-09-24T05:35:21Z Match extended to 334 deals (2,004 hands) via --resume; continued from 628 hands.
- 2026-09-24T05:45:41Z Added calibrated regular-type opponents (NoisyModelAgent: reg80 T=1.5 ~79% GTO, reg75 T=2.0 ~74%, rec68 T=3.0 ~68%, measured on 200 test spots; argmax = 89.5% on that sample). Page mixes + ledger updated.
- 2026-09-24T06:11:10Z match1 (vs tag,tag,tag,station,random) archived in arena/archive/; match2-regulars started: 334 deals vs reg80,reg80,reg75,rec68,tag.
- 2026-09-24T06:15:49Z 3-HANDED ARENA: engine/run/server made seat-aware (3-handed = 6-max with 'UTG folds, HJ folds, CO folds' prefix); arena3/ page on :9011; match3seat started: 668 deals (2,004 hands) vs reg80,tag.
- 2026-09-24T17:34:13Z Pod being stopped by user: both arena matches stopped and archived (arena/archive, arena3/archive), tunnel closed. Arena pages on :9010/:9011 left up showing final partial results.
- 2026-09-24T17:35:05Z BUG: engine lacked Automation.RUNOUT_COUNT_SELECTION -> hands with everyone all-in before the river ended unfinished (bets lost, pot unawarded). All three archived matches (match1, match2-regulars, match3seat) are INVALID for win rates. Fixed; zero-sum verified over bot-only hands.
- 2026-09-24T17:35:32Z Voided-hand audit: match1 46/1700 hands voided (model -1195 bb inside them), match2-regulars 13/2004 (model -203 bb), match3seat 0/2004 -> match3seat result VALID: +6.8 bb/100 ± 17.2 vs reg80+tag (reg80 +2.9, tag -9.7). 6-max matches to be rerun after the fix.
- 2026-09-24T17:36:13Z Engine verified zero-sum after fix (only 3-way split-pot rounding of 0.01 remains). Pod stopped by user; arena pages left up (:9010 flagged invalid, :9011 valid 3-handed result).
- 2026-09-24T17:39:02Z Arena pages :9010 and :9011 stopped at user request; files and archives kept.
- 2026-09-24T18:00:42Z SECOND HALF launched on Vast.ai instance 52459787 (RTX 5090 32 GB, <gpu-host>, alias vast5090, $0.47/h, image vastai/pytorch cuda-12.8.1, 16 GB disk): VPS key added via API; kev installed into /venv/main (torch 2.11+cu128) with --no-deps; src/run_second_half.sh = setup -> pilot (2k spots) -> resume from runs/kev4b-half with --start_at 275020, batch 8, no ckpt, save/val every 50k -> eval after_full.
- 2026-09-24T18:09:14Z 5090 pilot passed: resumed at step 34,503/68,755 (seen 275,020), ~0.05 s/spot cumulative in the pilot (~20-25 spots/s, Blackwell kernels likely on a fallback path), 23.5 GB peak. Second-half run started.
- 2026-09-24T18:47:50Z Second half checkpoint 300k: val overall 87.05%, pre-flop 93.9%, post-flop 84.8% (2k val). Run at ~32 spots/s on the 5090.
- 2026-09-24T20:48Z FULL RUN DONE (Kev-4B, all 550,040 spots, one continuous 1-epoch schedule across two pods). Fixed TEST sets:
  PRE-FLOP exact 91.7% / action 92.0%  (after half: 92.7 / 92.9; paper Llama-3-8B 80.1 / 82.3)
  POST-FLOP exact 88.11% / action 88.54% (after half: 84.5 / 84.9; paper 76.5 / 79.1); by street: Flop 87.1, Turn 88.0, River 88.3
  Latency 41 ms (5090, fp32 exact path). Validation curve second half: 300k 87.05, 350k 88.5, 400k 89.4, 450k 89.9, 500k 90.15, 550k 89.85.
- 2026-09-24T20:56:16Z Poker dashboard (:9008) stopped at user request; final merged state saved to dashboard/last_state.json.
2026-09-24T23:20:17Z SERVING relaunched on Vast instance 52497596 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
- 2026-09-24 GPU: old Vast instance gone; new Vast instance 52497596 (RTX 5090, <gpu-host>) set up by src/launch_vast_serving.sh (kev into /venv/main, checkpoint copied, kev.serve :8009, tunnel). Desk :9012 reports model online (not stub). Stale tunnel loop to the old instance closed.
2026-09-25T17:39:26Z SERVING relaunched on Vast instance 52624197 (:, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-25T18:52:04Z SERVING relaunched on Vast instance 52634079 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-26T05:10:44Z SERVING relaunched on Vast instance 52634079 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-26T18:04:17Z SERVING relaunched on Vast instance 52634079 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-27T01:41:57Z SPIN ARENA: arena25/ on :9014, run.py --seats 3 --stack 25 --deals 700 --opponents reg80,reg75 (model 100bb-trained, stacks reset to 25bb each hand)
2026-09-27T02:03:28Z SPIN ARENA stopped by user (:9014 closed); partial results kept in arena25/
2026-09-27T06:58:59Z SERVING relaunched on Vast instance 52901687 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-27T07:07:14Z SERVING moved: old Quebec 3090 (52634079) lost its GPU while paused; new RTX 3090 52901687 California $0.126/h serving runs/kev4b-full
2026-09-27T07:58:45Z California 3090 (52901687) had an unstable SSH host (connections reset every minute); all pods stopped for the night: 52634079 Quebec, 52901687 California, 52910182 Utah (never started serving). Tunnel script now self-healing (watchdog).
2026-09-27T08:10:55Z SERVING relaunched on Vast instance 52911710 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-27T19:22:33Z SPIN TEST C started: runC/ on :9016, model seat uses the 25bb guide menu (min-raise, re-jam, 33% c-bet, commit rule), opponents unchanged; 4 shards x 1250, seeds 100-103
2026-09-27T20:39:27Z SPIN TEST D started: runD/ on :9017, line-up Kev-4B test C (guide menu, tracked) vs Kev-4B as trained vs Reg75; 4 shards x 1250, seeds 100-103
2026-09-27T23:57:38Z SPIN TESTS finished (runA model as trained, runB 25bb sizing, 5000 clean hands each; outage hands discarded); GPU 52911710 stopped automatically
2026-09-28T03:20:45Z SERVING relaunched on Vast instance 52911710 (<gpu-host>, RTX 5090): kev.serve --run runs/kev4b-full :8009 + tunnel
2026-09-28T06:31:30Z SPIN fine-tune launched on Vast instance 53098963 (<gpu-host>, RTX 5090): kev4b-full + 150k chart spots + 150k PokerBench -> runs/kev4b-spin
2026-09-28T06:33:40Z SPIN fine-tune finished; kev4b-spin + results copied to the VPS (verified); instance 53098963 stopped
2026-09-28T08:01:50Z DUPLICATE Spin & Go finished (runE: Kev-4B 25bb guide vs Kev-4B vs Reg75, ~20k hands); A4000 52911710 stopped automatically
2026-09-30T00:52:05Z kev4b-merged fine-tune launched on Vast 3090 53430151: copy of kev4b-spin + 300k spots (130k PokerBench incl. 90k stack-aware, 90k Spin charts, 80k 6-max push/fold) -> runs/kev4b-merged
2026-09-30T14:44:26Z kev4b-merged fine-tune finished; checkpoint + results copied to the VPS (runs/kev4b-merged, results/merged_ft); originals serving the desk again
