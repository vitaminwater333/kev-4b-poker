"""Patch kev/train.py: --save_every N (records), --eval_data PATH, --eval_n K, --stop_after N, --start_at N.
Checkpoints go to <out>/ckpt-<records_seen>/ with a val accuracy line appended to <out>/curve.jsonl. The LR schedule is
always computed for the whole data file, so a run stopped at --stop_after and resumed with --start_at is one continuous run."""
import sys, re
p = sys.argv[1]; s = open(p).read()
if "--save_every" in s: print("kev/train.py already patched"); sys.exit(0)
s = s.replace('    ap.add_argument("--seed", type=int, default=0)\n',
'''    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=0, help="save a checkpoint (and evaluate --eval_data) every N records seen")
    ap.add_argument("--eval_data", default="", help="labelled JSONL scored at every checkpoint (accuracy = argmax matches label)")
    ap.add_argument("--eval_n", type=int, default=2000)
    ap.add_argument("--stop_after", type=int, default=0, help="stop the run after this many records (schedule stays sized for the full file)")
    ap.add_argument("--start_at", type=int, default=0, help="resume: skip this many records of the seeded order and advance the schedule accordingly")
''')
# helper functions inserted before main()
s = s.replace('def main():\n', '''def save_ckpt(model, tok, meta, out_dir, tag, seen):
    d = out_dir / f"ckpt-{tag}"; d.mkdir(parents=True, exist_ok=True)
    model.lm.save_pretrained(d); m = Meta(**{k: getattr(meta, k) for k in ("base", "base_revision", "lora", "head_dim", "option_isolation", "special_embeddings", "weights_dtype", "holdout")})
    m.head, m.extra = model.head.state_dict(), {"records_seen": seen}; write_meta(d, m); tok.save_pretrained(d); return d

@torch.no_grad()
def quick_eval(model, tok, path, n, autocast):
    model.eval(); recs = load_records(path)[:n]; hit = tot = 0; by = {}
    for r in recs:
        rec = materialize(r); enc = model.encode(tok, rec, strict=False)
        with autocast: logits = model.forward(enc)
        split = "preflop" if str(r.get("state", {}).get("street", "")).lower() == "preflop" else "postflop"
        for z, q in zip(logits, rec["questions"]):
            ok = int(int(z.argmax()) == q["label"]); hit += ok; tot += 1
            b = by.setdefault(split, [0, 0]); b[0] += ok; b[1] += 1
    model.train(); return {"val_acc": hit / max(tot, 1), **{f"val_{k}": v[0] / max(v[1], 1) for k, v in by.items()}}

def main():
''')
# resume: skip records and advance the scheduler
s = s.replace('    model.train(); t0 = time.time(); run = Counter(); step = seen = tokens_seen = peak_mem = 0\n',
'''    model.train(); t0 = time.time(); run = Counter(); step = seen = tokens_seen = peak_mem = 0
    skip_micro = math.ceil(a.start_at / a.batch) if a.start_at else 0
    if skip_micro:
        for _ in range(skip_micro // a.accum): sched.step(); step += 1
        seen = skip_micro * a.batch; print(f"resume: skipping {seen} records / {step} optimizer steps", flush=True)
    next_save = ((seen // a.save_every) + 1) * a.save_every if a.save_every else None
    stop_flag = False
''')
s = s.replace('        for mb in range(micro_per_epoch):\n            chunk = reqs[mb * a.batch : (mb + 1) * a.batch]\n',
'''        for mb in range(micro_per_epoch):
            if ep == 0 and mb < skip_micro: continue
            chunk = reqs[mb * a.batch : (mb + 1) * a.batch]
''')
s = s.replace('''                if step % 10 == 0:
                    print(f"ep{ep} step {step}/{steps} loss {run['ce']/run['n']:.3f} kl {run['kl']/max(run['kl_n'],1):.3f} anchor {run['anchor']/max(run['anchor_n'],1):.3f} {(time.time()-t0)/seen:.3f}s/rec", flush=True)
                    run = Counter()
''', '''                if step % 10 == 0:
                    print(f"ep{ep} step {step}/{steps} seen {seen} loss {run['ce']/run['n']:.3f} kl {run['kl']/max(run['kl_n'],1):.3f} anchor {run['anchor']/max(run['anchor_n'],1):.3f} {(time.time()-t0)/max(seen-(skip_micro*a.batch),1):.3f}s/rec", flush=True)
                    run = Counter()
            if next_save and seen >= next_save:
                d = save_ckpt(model, tok, meta, out_dir, str(seen), seen); next_save += a.save_every
                acc = quick_eval(model, tok, a.eval_data, a.eval_n, autocast) if a.eval_data else None
                with open(out_dir / "curve.jsonl", "a") as f: f.write(json.dumps({"records_seen": seen, "step": step, **(acc if isinstance(acc, dict) else {"val_acc": acc}), "elapsed_s": time.time() - t0, "ckpt": str(d)}) + "\\n")
                print(f"checkpoint {d} val_acc {acc}", flush=True)
            if a.stop_after and seen >= a.stop_after:
                stop_flag = True; print(f"stop_after reached at {seen} records", flush=True); break
        if stop_flag: break
''')
assert s.count("stop_flag") >= 3 and "def quick_eval" in s and "--save_every" in s
open(p, "w").write(s); print("kev/train.py patched")
