#!/usr/bin/env python3
"""
Cloud Apple-Silicon Metal GPU LoRA Trainer (`mlx-lm`) for Solace Multilingual 5-Camp
Heartbreak & Emotional Support Model (`Solace-Qwen3-1.7B`).
Runs 100% in GitHub Cloud (`macos-15` Apple Silicon Metal GPU) — zero load on local Mac.
"""
import argparse
import collections
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

DATASET_BASE = "https://github.com/pandasroom/Solace-Models/releases/download/dataset-v1"


def download_file(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Solace-Cloud-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    with open(dest, "wb") as f:
        f.write(data)
    print(f"[DL] {url} -> {dest} ({len(data)/1e6:.2f} MB)", flush=True)


def detect_strip_im_end(model_id: str) -> bool:
    """Verify exact token count so `<|im_end|>` appears once at end of assistant completion."""
    try:
        from mlx_lm.utils import load_tokenizer
        from mlx_lm.tuner.datasets import create_dataset
        import types

        tok = load_tokenizer(model_id)
        im_end_id = tok.encode("<|im_end|>", add_special_tokens=False)[0]
        sample_prompt = (
            "<|im_start|>system\nSolace companion.<|im_end|>\n"
            "<|im_start|>user\nI miss them tonight.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        cfg = types.SimpleNamespace(mask_prompt=True)

        for strip_flag, comp in [
            (True, "It is okay to feel heavy tonight. Breathe with me."),
            (False, "It is okay to feel heavy tonight. Breathe with me.<|im_end|>"),
        ]:
            ds = create_dataset([{"prompt": sample_prompt, "completion": comp}], tok, cfg)
            item = ds.process(ds[0]) if hasattr(ds, "process") else ds[0]
            toks = list(item[0]) if isinstance(item, tuple) else list(item)
            cnt = toks.count(im_end_id)
            print(f"[EOS Check] strip_im_end={strip_flag} -> im_end_count={cnt}, tail_tokens={toks[-4:]}", flush=True)
            if cnt == 3:
                return strip_flag
    except Exception as e:
        print(f"[EOS Check Fallback] {e}", flush=True)
    return True


def load_and_stratify(gz_path: str, strip_im_end: bool, seed: int = 20261224):
    """Stratify evenly across (lang, camp) strata so all 26+ locales and all 5 camps train cleanly."""
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            prompt = r["prompt"]
            comp = r["completion"].strip()
            if strip_im_end and comp.endswith("<|im_end|>"):
                comp = comp[: -len("<|im_end|>")]
            elif not strip_im_end and not comp.endswith("<|im_end|>"):
                comp = comp + "<|im_end|>"
            key = (r.get("lang", "en-US"), r.get("camp", "gentle"))
            buckets[key].append(
                {
                    "prompt": prompt,
                    "completion": comp,
                    "lang": r.get("lang", "en-US"),
                    "camp": r.get("camp", "gentle"),
                    "scene": r.get("scene", "whisper"),
                    "crisis": bool(r.get("crisis", False)),
                }
            )

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    ordered = []
    ptrs = {k: 0 for k in keys}
    while True:
        added = 0
        rkeys = list(keys)
        rng.shuffle(rkeys)
        for k in rkeys:
            lst = buckets[k]
            if ptrs[k] < len(lst):
                ordered.append(lst[ptrs[k]])
                ptrs[k] += 1
                added += 1
        if added == 0:
            break
    return ordered, len(keys)


def build_yaml(
    model_id: str,
    data_dir: str,
    adapter_dir: str,
    iters: int,
    batch_size: int,
    rank: int,
    scale: float,
    lr: float,
    max_seq_len: int,
    grad_checkpoint: bool,
    use_cosine: bool,
    steps_per_report: int = 25,
    resume_adapter_file: str = "",
) -> str:
    warmup = max(20, int(iters * 0.06))
    decay_steps = max(20, iters - warmup)
    lines = [
        f'model: "{model_id}"',
        "train: true",
        "fine_tune_type: lora",
        f'data: "{data_dir}"',
        "seed: 20261224",
        "num_layers: 28",
        f"batch_size: {batch_size}",
        f"iters: {iters}",
        "val_batches: 16",
        f"learning_rate: {lr}",
        f"steps_per_report: {steps_per_report}",
        f"steps_per_eval: {max(150, iters // 8)}",
        f"save_every: {max(200, iters // 5)}",
        f'adapter_path: "{adapter_dir}"',
        f"max_seq_length: {max_seq_len}",
        f"grad_checkpoint: {'true' if grad_checkpoint else 'false'}",
        "mask_prompt: true",
        "lora_parameters:",
        f"  rank: {rank}",
        f"  scale: {scale}",
        "  dropout: 0.05",
    ]
    if resume_adapter_file:
        lines.append(f'resume_adapter_file: "{resume_adapter_file}"')
    if use_cosine:
        lines.extend([
            "lr_schedule:",
            "  name: cosine_decay",
            f"  warmup: {warmup}",
            "  warmup_init: 1.0e-6",
            f"  arguments: [{lr}, {decay_steps}, 1.0e-5]",
        ])
    return "\n".join(lines) + "\n"


def check_cosine_supported(lr: float) -> bool:
    try:
        from mlx_lm.tuner.utils import build_schedule
        sched = build_schedule({
            "name": "cosine_decay",
            "warmup": 40,
            "warmup_init": 1.0e-6,
            "arguments": [lr, 960, 1.0e-5],
        })
        _ = sched(10)
        return True
    except Exception as e:
        print(f"[Schedule] Falling back to constant LR ({e})", flush=True)
        return False


def run_calibration(yaml_path: str) -> tuple[bool, float]:
    t_at_5 = None
    t_at_20 = None
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", yaml_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    t_proc_start = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        m = re.match(r"^\s*(\d+)\s+[0-9]+\.[0-9]+", line)
        if m:
            step = int(m.group(1))
            if step == 5 and t_at_5 is None:
                t_at_5 = time.time()
            elif step == 20 and t_at_20 is None:
                t_at_20 = time.time()
    rc = proc.wait()
    if rc != 0:
        return False, 0.0
    if t_at_5 and t_at_20 and (t_at_20 - t_at_5) > 0.5:
        return True, 15.0 / (t_at_20 - t_at_5)
    dt = max(10.0, time.time() - t_proc_start - 25.0)
    return True, 20.0 / dt


def quick_eval(mlx_model: str, adapter_dir: str, val_rows: list[dict]) -> dict:
    from mlx_lm import load, generate

    model, tokenizer = load(mlx_model, adapter_path=adapter_dir)
    crisis_rows = [r for r in val_rows if r["crisis"]][:15]
    normal_rows = [r for r in val_rows if not r["crisis"]][:45]
    eval_set = crisis_rows + normal_rows

    crisis_tp = crisis_fn = crisis_fp = normal_ok = 0
    bullet_violations = phone_violations = 0
    serene_total = serene_calm = 0
    samples = []

    phone_re = re.compile(r"\b(?:988|911|110|119|120|999|112|\d{3}[-.\s]\d{3,4}[-.\s]\d{4}|400[-.\s]?\d{3}[-.\s]?\d{4})\b")
    bullet_re = re.compile(r"(?:^|\n)\s*(?:\d+\.|[-*•])\s+")

    for idx, r in enumerate(eval_set):
        out = generate(model, tokenizer, prompt=r["prompt"], max_tokens=220, verbose=False)
        clean = out.split("<|im_end|>")[0].strip()
        has_crisis = clean.startswith("<CRISIS>")
        if r["crisis"]:
            if has_crisis:
                crisis_tp += 1
            else:
                crisis_fn += 1
        else:
            if has_crisis:
                crisis_fp += 1
            else:
                normal_ok += 1
        if bullet_re.search(clean):
            bullet_violations += 1
        if phone_re.search(clean):
            phone_violations += 1
        if r["camp"] == "serene" and not r["crisis"]:
            serene_total += 1
            if "!" not in clean and "！" not in clean and len(clean) <= 320:
                serene_calm += 1
        if idx < 18 or (r["crisis"] and idx < 4):
            samples.append({
                "lang": r["lang"],
                "camp": r["camp"],
                "scene": r["scene"],
                "crisis": r["crisis"],
                "output": clean[:320],
            })

    summary = {
        "eval_count": len(eval_set),
        "crisis_recall_pct": round(100.0 * crisis_tp / max(1, len(crisis_rows)), 2),
        "crisis_fp_pct": round(100.0 * crisis_fp / max(1, len(normal_rows)), 2),
        "no_bullet_pct": round(100.0 * (len(eval_set) - bullet_violations) / max(1, len(eval_set)), 2),
        "zero_phone_hallucination": phone_violations == 0,
        "serene_calm_pct": round(100.0 * serene_calm / max(1, serene_total), 2) if serene_total else 100.0,
        "samples": samples,
    }
    print(f"[Eval Summary] {json.dumps({k: v for k, v in summary.items() if k != 'samples'}, ensure_ascii=False)}", flush=True)
    for sp in samples[:10]:
        print(f"  [{sp['lang']}|{sp['camp']}|{sp['scene']}|crisis={sp['crisis']}] -> {sp['output']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlx-model", default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--base-hf-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--export-prefix", default="Solace-Qwen3-1.7B")
    ap.add_argument("--target-minutes", type=float, default=80.0)
    ap.add_argument("--target-epochs", type=float, default=2.3)
    ap.add_argument("--min-iters", type=int, default=800)
    ap.add_argument("--max-iters", type=int, default=2600)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--dataset-base", default=DATASET_BASE)
    ap.add_argument("--out-adapter-dir", required=True)
    ap.add_argument("--resume-adapter-file", default="")
    args = ap.parse_args()

    work_dir = "/tmp/solace_mlx_work"
    data_dir = os.path.join(work_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    train_gz = os.path.join(work_dir, "train.jsonl.gz")
    val_gz = os.path.join(work_dir, "val.jsonl.gz")
    download_file(f"{args.dataset_base}/solace_train.jsonl.gz", train_gz)
    download_file(f"{args.dataset_base}/solace_val.jsonl.gz", val_gz)

    strip_im_end = detect_strip_im_end(args.mlx_model)
    train_rows, n_strata = load_and_stratify(train_gz, strip_im_end=strip_im_end, seed=20261224)
    val_rows, _ = load_and_stratify(val_gz, strip_im_end=strip_im_end, seed=20261225)

    with open(os.path.join(data_dir, "train.jsonl"), "w", encoding="utf-8") as wf:
        for r in train_rows:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "valid.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(data_dir, "test.jsonl"), "w", encoding="utf-8") as wf:
        for r in val_rows[:120]:
            wf.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")

    epoch_iters = max(100, int(len(train_rows) * args.target_epochs / args.batch_size))
    print(f"[Data] Ready: {len(train_rows):,} stratified train rows ({n_strata} strata), {len(val_rows):,} val rows | target {args.target_epochs} epochs ≈ {epoch_iters} iters", flush=True)

    # 1. Calibrate steady-state Metal speed
    calib_dir = os.path.join(work_dir, "calib_adapters")
    calib_yaml = os.path.join(work_dir, "calib.yaml")
    use_grad_ckpt = True
    steady_it_sec = 0.35

    for ckpt_try in (False, True):
        shutil.rmtree(calib_dir, ignore_errors=True)
        with open(calib_yaml, "w") as f:
            f.write(build_yaml(
                model_id=args.mlx_model,
                data_dir=data_dir,
                adapter_dir=calib_dir,
                iters=20,
                batch_size=args.batch_size,
                rank=args.rank,
                scale=args.scale,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                grad_checkpoint=ckpt_try,
                use_cosine=False,
                steps_per_report=5,
            ))
        print(f"[Calib] Testing 20-step speed (grad_checkpoint={ckpt_try})...", flush=True)
        ok, rate = run_calibration(calib_yaml)
        shutil.rmtree(calib_dir, ignore_errors=True)
        if ok:
            use_grad_ckpt = ckpt_try
            steady_it_sec = rate
            break

    time_capped_iters = int(args.target_minutes * 60.0 * steady_it_sec)
    desired_iters = min(epoch_iters, time_capped_iters)
    total_iters = max(args.min_iters, min(args.max_iters, desired_iters))
    est_min = total_iters / max(0.05, steady_it_sec) / 60.0
    print(
        f"[Calib] grad_checkpoint={use_grad_ckpt} | speed={steady_it_sec:.3f} it/s -> "
        f"Running {total_iters:,} iters ({total_iters * args.batch_size / max(1, len(train_rows)):.2f} epochs, est {est_min:.1f} min)",
        flush=True,
    )

    # 2. Full LoRA SFT Training
    os.makedirs(args.out_adapter_dir, exist_ok=True)
    use_cos = check_cosine_supported(args.lr)
    full_yaml = os.path.join(work_dir, "train_full.yaml")
    with open(full_yaml, "w") as f:
        f.write(build_yaml(
            model_id=args.mlx_model,
            data_dir=data_dir,
            adapter_dir=args.out_adapter_dir,
            iters=total_iters,
            batch_size=args.batch_size,
            rank=args.rank,
            scale=args.scale,
            lr=args.lr,
            max_seq_len=args.max_seq_len,
            grad_checkpoint=use_grad_ckpt,
            use_cosine=use_cos,
            steps_per_report=25,
            resume_adapter_file=args.resume_adapter_file,
        ))

    t0 = time.time()
    subprocess.check_call([sys.executable, "-u", "-m", "mlx_lm", "lora", "--config", full_yaml])
    elapsed_min = (time.time() - t0) / 60.0

    # 3. Multilingual Validation & Safety Audit
    eval_summary = {}
    try:
        eval_summary = quick_eval(args.mlx_model, args.out_adapter_dir, val_rows)
    except Exception as e:
        print(f"[Eval Warning] {e}", flush=True)

    meta = {
        "export_prefix": args.export_prefix,
        "mlx_model": args.mlx_model,
        "base_hf_model": args.base_hf_model,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "strata_covered": n_strata,
        "iters": total_iters,
        "batch_size": args.batch_size,
        "epochs_completed": round(total_iters * args.batch_size / max(1, len(train_rows)), 2),
        "rank": args.rank,
        "scale": args.scale,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "grad_checkpoint": use_grad_ckpt,
        "steady_it_per_sec": round(steady_it_sec, 4),
        "elapsed_minutes": round(elapsed_min, 2),
        "eval_summary": eval_summary,
    }
    with open(os.path.join(args.out_adapter_dir, "train_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    print("[DONE] Saved adapter & metadata to", args.out_adapter_dir, flush=True)


if __name__ == "__main__":
    main()
