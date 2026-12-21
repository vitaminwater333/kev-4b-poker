// One post-flop solve per stdin JSON line -> one JSON result line on stdout.
// job: {id, oop_range, ip_range, flop "Ks7h2d", pot, eff_stack (chips, 1 = 0.1 BB), seed, max_iter?, time_cap?, k?}
// Tree (defaults, overridable per job): flop/turn/river 75% + all-in, raises 3.5x + all-in; stop at target_pct (1%) of the pot.
// Output: per decision node a sample of the acting player's hands (by reach weight) with their action probabilities.
use postflop_solver::*;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn unif(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

fn act_str(a: &Action) -> Value {
    match a {
        Action::Fold => json!(["fold", 0]), Action::Check => json!(["check", 0]), Action::Call => json!(["call", 0]),
        Action::Bet(x) => json!(["bet", x]), Action::Raise(x) => json!(["raise", x]), Action::AllIn(x) => json!(["allin", x]),
        _ => json!(["other", 0]),
    }
}

fn dump(game: &mut PostFlopGame, name: &str, path: &Vec<Value>, rng: &mut Rng, k: usize, pot0: i32) -> Value {
    game.cache_normalized_weights();
    let p = game.current_player();
    let acts: Vec<Action> = game.available_actions();
    let cards = game.private_cards(p).to_vec();
    let w = game.normalized_weights(p).to_vec();
    let strat = game.strategy();
    let n = cards.len();
    let tot: f64 = w.iter().map(|&x| x as f64).sum();
    let mut hands = vec![];
    if tot > 0.0 {
        let mut picked = std::collections::HashSet::new();
        for _ in 0..(k * 4) {
            if picked.len() >= k { break; }
            let mut r = rng.unif() * tot; let mut idx = n - 1;
            for i in 0..n { r -= w[i] as f64; if r <= 0.0 { idx = i; break; } }
            if !picked.insert(idx) { continue; }
            let (c1, c2) = cards[idx];
            let probs: Vec<f64> = (0..acts.len()).map(|a| (strat[a * n + idx] as f64 * 1000.0).round() / 1000.0).collect();
            hands.push(json!({"cards": holes_to_strings(&[(c1, c2)]).unwrap()[0], "w": w[idx], "probs": probs}));
        }
    }
    let tb = game.total_bet_amount();
    let board: Vec<String> = game.current_board().iter().map(|&c| card_to_string(c).unwrap()).collect();
    json!({"node": name, "player": if p == 0 {"OOP"} else {"IP"}, "board": board, "path": path, "pot": pot0 + tb[0] + tb[1],
           "bets_total": tb, "actions": acts.iter().map(act_str).collect::<Vec<_>>(), "range_weight": tot, "hands": hands})
}

fn main() {
    let stdin = io::stdin(); let mut out = io::stdout();
    for line in stdin.lock().lines() {
        let line = match line { Ok(l) => l, Err(_) => break };
        if line.trim().is_empty() { continue; }
        let job: Value = match serde_json::from_str(&line) { Ok(v) => v, Err(e) => { println!("{}", json!({"error": format!("bad json: {e}")})); continue; } };
        let id = job["id"].clone(); let t0 = Instant::now();
        let res = (|| -> Result<Value, String> {
            let pot = job["pot"].as_i64().ok_or("pot")? as i32; let eff = job["eff_stack"].as_i64().ok_or("eff")? as i32;
            let max_iter = job["max_iter"].as_u64().unwrap_or(300) as u32; let cap = job["time_cap"].as_f64().unwrap_or(240.0);
            let k = job["k"].as_u64().unwrap_or(10) as usize;
            let mut rng = Rng(job["seed"].as_u64().unwrap_or(1).wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let cc = CardConfig {
                range: [job["oop_range"].as_str().ok_or("oop")?.parse().map_err(|e| format!("oop range: {e}"))?,
                        job["ip_range"].as_str().ok_or("ip")?.parse().map_err(|e| format!("ip range: {e}"))?],
                flop: flop_from_str(job["flop"].as_str().ok_or("flop")?).map_err(|e| format!("flop: {e}"))?, turn: NOT_DEALT, river: NOT_DEALT };
            let sz = |k: &str, d: &str| job[k].as_str().unwrap_or(d).to_string();
            let rz = sz("raise", "3.5x, a");
            let flop = BetSizeOptions::try_from((sz("flop_bets", "75%, a").as_str(), rz.as_str())).map_err(|e| format!("sizes: {e}"))?;
            let turn = BetSizeOptions::try_from((sz("turn_bets", "75%, a").as_str(), rz.as_str())).map_err(|e| format!("sizes: {e}"))?;
            let river = BetSizeOptions::try_from((sz("river_bets", "75%, a").as_str(), rz.as_str())).map_err(|e| format!("sizes: {e}"))?;
            let tc = TreeConfig { initial_state: BoardState::Flop, starting_pot: pot, effective_stack: eff, rake_rate: 0.0, rake_cap: 0.0,
                flop_bet_sizes: [flop.clone(), flop], turn_bet_sizes: [turn.clone(), turn], river_bet_sizes: [river.clone(), river],
                turn_donk_sizes: None, river_donk_sizes: None, add_allin_threshold: 1.5, force_allin_threshold: 0.15, merging_threshold: 0.1 };
            let tree = ActionTree::new(tc).map_err(|e| format!("tree: {e}"))?;
            let mut game = PostFlopGame::with_config(cc, tree).map_err(|e| format!("game: {e}"))?;
            let (mem, memc) = game.memory_usage(); let compress = mem > 6 * (1u64 << 30);
            game.allocate_memory(compress);
            let target = pot as f32 * job["target_pct"].as_f64().unwrap_or(1.0) as f32 / 100.0; let mut expl = f32::MAX; let mut it = 0;
            while it < max_iter {
                solve_step(&game, it); it += 1;
                if it % 10 == 0 { expl = compute_exploitability(&game); if expl <= target || t0.elapsed().as_secs_f64() > cap { break; } }
            }
            finalize(&mut game);
            let mut nodes = vec![];
            // flop root (OOP)
            game.back_to_root(); nodes.push(dump(&mut game, "flop_oop_root", &vec![], &mut rng, k, pot));
            let root_acts = game.available_actions();
            for (i, a) in root_acts.iter().enumerate() {
                game.back_to_root(); game.play(i); let p1 = vec![act_str(a)];
                if game.is_terminal_node() || game.is_chance_node() { continue; }
                let nm = if matches!(a, Action::Check) { "flop_ip_vs_check".to_string() } else { format!("flop_ip_vs_bet{i}") };
                nodes.push(dump(&mut game, &nm, &p1, &mut rng, k, pot));
                let ip_acts = game.available_actions();
                for (j, b) in ip_acts.iter().enumerate() {
                    game.back_to_root(); game.apply_history(&[i, j]); let p2 = vec![act_str(a), act_str(b)];
                    if game.is_terminal_node() { continue; }
                    if game.is_chance_node() {
                        // flop closed (check-check or bet-call): deal one random turn card, dump the turn root + IP's reply to a check
                        let mask = game.possible_cards(); let opts: Vec<usize> = (0..52).filter(|c| mask & (1u64 << c) != 0).collect();
                        if opts.is_empty() { continue; }
                        let card = opts[(rng.next() as usize) % opts.len()];
                        game.play(card);
                        if game.is_terminal_node() || game.is_chance_node() { continue; }
                        let tag = if matches!(a, Action::Check) { "xx" } else { "bc" };
                        let mut p3 = p2.clone(); p3.push(json!(["deal", card_to_string(card as u8).unwrap()]));
                        nodes.push(dump(&mut game, &format!("turn_oop_root_{tag}"), &p3, &mut rng, k, pot));
                        let tacts = game.available_actions(); let h = game.history().to_vec();
                        for (m, c) in tacts.iter().enumerate() {
                            game.back_to_root(); game.apply_history(&h); game.play(m);
                            if game.is_terminal_node() || game.is_chance_node() { continue; }
                            let mut p4 = p3.clone(); p4.push(act_str(c));
                            let nm = if matches!(c, Action::Check) { format!("turn_ip_vs_check_{tag}") } else { format!("turn_ip_vs_bet{m}_{tag}") };
                            nodes.push(dump(&mut game, &nm, &p4, &mut rng, k, pot));
                        }
                        continue;
                    }
                    // OOP faces IP's bet (after check) or IP's raise (after OOP bet)
                    let nm = if matches!(a, Action::Check) { format!("flop_oop_vs_bet{j}") } else { format!("flop_oop_vs_raise{i}_{j}") };
                    nodes.push(dump(&mut game, &nm, &p2, &mut rng, k, pot));
                }
            }
            Ok(json!({"id": id, "iters": it, "expl_pct": 100.0 * expl as f64 / pot as f64, "secs": t0.elapsed().as_secs_f64(),
                      "mem_gb": (if compress { memc } else { mem }) as f64 / (1u64 << 30) as f64, "compressed": compress, "nodes": nodes}))
        })();
        let v = match res { Ok(v) => v, Err(e) => json!({"id": id, "error": e, "secs": t0.elapsed().as_secs_f64()}) };
        writeln!(out, "{}", v).unwrap(); out.flush().unwrap();
    }
}
