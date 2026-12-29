#!/usr/bin/env python3
"""
Cloud Pristine-FP16 LoRA Merger + GGUF F16 Converter + IQ4_XS / Q4_K_M Quantizer
for Solace-Qwen3-1.7B. Runs on GitHub Cloud `ubuntu-latest` with zero double-quantization loss.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_llama_cpp(llama_dir: str = "/tmp/llama.cpp") -> tuple[str, dict]:
    if not os.path.exists(llama_dir):
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", llama_dir])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", f"{llama_dir}/gguf-py"])

    env = os.environ.copy()
    bin_root = "/tmp/llama_bin"
    os.makedirs(bin_root, exist_ok=True)
    quant_bin = ""

    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases",
            headers={"User-Agent": "Solace-Cloud-Exporter/1.0"},
        )
        releases = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
        for rel in releases[:5]:
            for a in rel.get("assets", []):
                nm = a["name"].lower()
                if "ubuntu-x64" in nm and "bin" in nm and (nm.endswith(".tar.gz") or nm.endswith(".zip")):
                    if not any(x in nm for x in ("vulkan", "rocm", "sycl", "opencl")):
                        pkg = os.path.join(bin_root, a["name"])
                        urllib.request.urlretrieve(a["browser_download_url"], pkg)
                        ext_dir = os.path.join(bin_root, "extracted")
                        if nm.endswith(".tar.gz"):
                            with tarfile.open(pkg, "r:gz") as tf:
                                tf.extractall(ext_dir)
                        else:
                            with zipfile.ZipFile(pkg, "r") as zf:
                                zf.extractall(ext_dir)
                        found = glob.glob(f"{ext_dir}/**/llama-quantize", recursive=True)
                        if found:
                            cand = found[0]
                            os.chmod(cand, 0o755)
                            lib_dir = os.path.dirname(cand)
                            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
                            chk = subprocess.run([cand, "--help"], env=env, capture_output=True)
                            out_txt = (chk.stdout + chk.stderr).decode(errors="ignore").lower()
                            if "usage" in out_txt or "quantize" in out_txt:
                                quant_bin = cand
                                break
            if quant_bin:
                break
    except Exception as e:
        print(f"[llama.cpp] Prebuilt fetch info ({e}); building via CMake...", flush=True)

    if not quant_bin:
        subprocess.check_call([
            "cmake", "-B", f"{llama_dir}/build", "-S", llama_dir,
            "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF"
        ])
        subprocess.check_call(["cmake", "--build", f"{llama_dir}/build", "--target", "llama-quantize", "-j"])
        quant_bin = f"{llama_dir}/build/bin/llama-quantize"

    chk = subprocess.run([quant_bin, "--help"], env=env, capture_output=True)
    out_txt = (chk.stdout + chk.stderr).decode(errors="ignore").lower()
    assert "usage" in out_txt or "quantize" in out_txt, f"llama-quantize failed self-check: {out_txt}"
    print(f"[llama.cpp] Ready: {quant_bin}", flush=True)
    return quant_bin, env


def merge_lora_into_hf_fp16(base_hf_model: str, adapter_dir: str, merged_dir: str) -> int:
    sft_sub = os.path.join(adapter_dir, "sft", "adapter_model.safetensors")
    dpo_sub = os.path.join(adapter_dir, "dpo", "adapter_model.safetensors")
    peft_ad = os.path.join(adapter_dir, "adapter_model.safetensors")
    mlx_ad = os.path.join(adapter_dir, "adapters.safetensors")

    if os.path.exists(sft_sub):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        sft_dir = os.path.join(adapter_dir, "sft")
        dpo_dir = os.path.join(adapter_dir, "dpo")
        print(f"[Merge-2Stage] Stage 1: Merging SFT LoRA ({sft_dir}) onto pristine FP16 {base_hf_model}...", flush=True)
        shutil.rmtree(merged_dir, ignore_errors=True)
        os.makedirs(merged_dir, exist_ok=True)
        try:
            base_m = AutoModelForCausalLM.from_pretrained(base_hf_model, dtype=torch.float16, device_map="cpu")
        except TypeError:
            base_m = AutoModelForCausalLM.from_pretrained(base_hf_model, torch_dtype=torch.float16, device_map="cpu")
        merged = PeftModel.from_pretrained(base_m, sft_dir).merge_and_unload()
        n_layers = len([k for k in load_file(sft_sub).keys() if "lora_A" in k])
        if os.path.exists(dpo_sub):
            print(f"[Merge-2Stage] Stage 2: Merging DPO LoRA ({dpo_dir}) onto SFT-merged FP16 model...", flush=True)
            merged = PeftModel.from_pretrained(merged, dpo_dir).merge_and_unload()
            n_dpo = len([k for k in load_file(dpo_sub).keys() if "lora_A" in k])
            print(f"[Merge-2Stage] Merged {n_layers} SFT + {n_dpo} DPO LoRA matrices!", flush=True)
            n_layers += n_dpo
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok_src = sft_dir if os.path.exists(os.path.join(sft_dir, "tokenizer_config.json")) else base_hf_model
        AutoTokenizer.from_pretrained(tok_src).save_pretrained(merged_dir)
        del base_m, merged
        return n_layers

    if os.path.exists(peft_ad):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        print(f"[Merge-PEFT] Merging HuggingFace PEFT LoRA adapter onto pristine FP16 {base_hf_model}...", flush=True)
        shutil.rmtree(merged_dir, ignore_errors=True)
        os.makedirs(merged_dir, exist_ok=True)
        try:
            base_m = AutoModelForCausalLM.from_pretrained(base_hf_model, dtype=torch.float16, device_map="cpu")
        except TypeError:
            base_m = AutoModelForCausalLM.from_pretrained(base_hf_model, torch_dtype=torch.float16, device_map="cpu")
        merged = PeftModel.from_pretrained(base_m, adapter_dir).merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok_src = adapter_dir if os.path.exists(os.path.join(adapter_dir, "tokenizer_config.json")) else base_hf_model
        AutoTokenizer.from_pretrained(tok_src).save_pretrained(merged_dir)
        n_layers = len([k for k in load_file(peft_ad).keys() if "lora_A" in k])
        del base_m, merged
        print(f"[Merge-PEFT] Cleanly merged {n_layers} PEFT LoRA matrices onto pristine FP16!", flush=True)
        return n_layers

    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    ad_path = mlx_ad
    assert os.path.exists(ad_path), f"Missing {ad_path} (and no {peft_ad})"

    scale = 2.0
    if os.path.exists(cfg_path):
        acfg = json.load(open(cfg_path, encoding="utf-8"))
        scale = float(acfg.get("lora_parameters", {}).get("scale", scale))
    print(f"[Merge] Downloading pristine HF base model {base_hf_model} (LoRA scale={scale})...", flush=True)

    raw_base = "/tmp/raw_hf_base"
    shutil.rmtree(raw_base, ignore_errors=True)
    snapshot_download(repo_id=base_hf_model, local_dir=raw_base)

    ad_tensors = load_file(ad_path)
    lora_pairs = {}
    for k, v in ad_tensors.items():
        if k.endswith(".lora_a"):
            pref = k[: -len(".lora_a")]
            kb = pref + ".lora_b"
            assert kb in ad_tensors, f"Missing matching {kb}"
            lora_pairs[pref] = (v, ad_tensors[kb])
    assert len(lora_pairs) > 0, "Zero LoRA pairs found in adapters.safetensors!"

    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)

    for fn in os.listdir(raw_base):
        src = os.path.join(raw_base, fn)
        if os.path.isfile(src) and not fn.endswith(".safetensors"):
            shutil.copy2(src, os.path.join(merged_dir, fn))

    candidate_map = {}
    for pref, pair in lora_pairs.items():
        candidate_map[f"{pref}.weight"] = (pref, pair)
        candidate_map[f"model.{pref}.weight"] = (pref, pair)
        if pref.startswith("model."):
            candidate_map[f"{pref[len('model.'):]}.weight"] = (pref, pair)

    matched_prefs = set()
    st_files = sorted(glob.glob(os.path.join(raw_base, "*.safetensors")))
    assert st_files, f"No safetensors found in {raw_base}"

    for st_path in st_files:
        fname = os.path.basename(st_path)
        tensors = load_file(st_path)
        out_tensors = {}
        for wk, wv in tensors.items():
            if wk in candidate_map:
                pref, (la, lb) = candidate_map[wk]
                delta = (scale * lb.float().T) @ la.float().T
                assert delta.shape == wv.shape, f"Shape mismatch on {wk}: {delta.shape} vs {wv.shape}"
                out_tensors[wk] = (wv.float() + delta).to(torch.float16).contiguous()
                matched_prefs.add(pref)
            else:
                out_tensors[wk] = wv.to(torch.float16).contiguous() if wv.is_floating_point() else wv
        save_file(out_tensors, os.path.join(merged_dir, fname), metadata={"format": "pt"})
        del tensors, out_tensors

    shutil.rmtree(raw_base, ignore_errors=True)
    print(f"[Merge] Applied {len(matched_prefs)}/{len(lora_pairs)} LoRA layers onto pristine FP16 weights!", flush=True)
    assert len(matched_prefs) == len(lora_pairs), f"Unmatched LoRA layers: {set(lora_pairs.keys()) - matched_prefs}"
    return len(matched_prefs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-hf-model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--export-prefix", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    llama_dir = "/tmp/llama.cpp"
    quant_bin, quant_env = ensure_llama_cpp(llama_dir)

    merged_dir = f"/tmp/merged_{args.export_prefix}"
    n_merged = merge_lora_into_hf_fp16(args.base_hf_model, args.adapter_dir, merged_dir)

    f16_gguf = f"/tmp/{args.export_prefix}-F16.gguf"
    print(f"[GGUF] Converting {merged_dir} -> {f16_gguf} ...", flush=True)
    subprocess.check_call([
        sys.executable, f"{llama_dir}/convert_hf_to_gguf.py",
        merged_dir, "--outfile", f16_gguf, "--outtype", "f16"
    ])
    shutil.rmtree(merged_dir, ignore_errors=True)

    exports = []
    for qtype in ("IQ4_XS", "Q4_K_M"):
        out_fn = f"{args.export_prefix}-{qtype}.gguf"
        out_path = os.path.join(args.out_dir, out_fn)
        print(f"[Quantize] {args.export_prefix} -> {qtype} ({out_path}) ...", flush=True)
        subprocess.check_call([quant_bin, f16_gguf, out_path, qtype], env=quant_env)
        with open(out_path, "rb") as gf:
            magic = gf.read(4)
        assert magic == b"GGUF", f"Bad GGUF header on {out_path}: {magic}"
        sz = os.path.getsize(out_path)
        assert sz > 500_000_000, f"Unexpectedly small GGUF ({sz} B)"
        digest = sha256_file(out_path)
        exports.append({"filename": out_fn, "quant": qtype, "bytes": sz, "mb": round(sz / 1e6, 2), "sha256": digest})
        print(f"[OK] {out_fn}: {sz:,} bytes ({sz/1e6:.1f} MB) | sha256={digest}", flush=True)

    os.remove(f16_gguf)

    # Also archive the raw MLX LoRA adapter zip for future reuse / MLX-Swift conversion
    adapter_zip = os.path.join(args.out_dir, f"{args.export_prefix}_lora_adapters.zip")
    shutil.make_archive(adapter_zip[:-4], "zip", args.adapter_dir)

    train_meta = {}
    tm_path = os.path.join(args.adapter_dir, "train_meta.json")
    if os.path.exists(tm_path):
        train_meta = json.load(open(tm_path, encoding="utf-8"))

    manifest = {
        "model": args.export_prefix,
        "base_hf_model": args.base_hf_model,
        "merged_lora_layers": n_merged,
        "train_meta": train_meta,
        "exports": exports,
    }
    manifest_path = os.path.join(args.out_dir, f"{args.export_prefix}_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)
    print(f"[COMPLETE] Exported all GGUFs & manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
