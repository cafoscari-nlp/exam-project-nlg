"""Run original-text perplexity and three text-generation baselines."""
import argparse
import csv
import gc
import hashlib
import json
import math
import platform
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty data with unique IDs")
    return rows


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_document(model, ids, device, context=1024, stride=512):
    """Score each original token after position zero exactly once, using gold context."""
    import torch
    if not 1 <= stride < context:
        raise ValueError("Require 1 <= stride < context")
    total_nll, count, previous_end = 0.0, 0, 0
    with torch.inference_mode():
        for start in range(0, len(ids), stride):
            end = min(start + context, len(ids))
            first = max(previous_end, start + 1)
            if first < end:
                chunk = torch.tensor([ids[start:end]], device=device)
                logits = model(input_ids=chunk, use_cache=False).logits
                # Logit at position j-1 predicts token j. Mask previously scored targets.
                prediction = logits[:, first-start-1:-1, :].float()
                target = chunk[:, first-start:]
                loss = torch.nn.functional.cross_entropy(
                    prediction.reshape(-1, prediction.shape[-1]), target.reshape(-1), reduction="none")
                total_nll += loss.cpu().double().sum().item()
                count += target.numel()
            previous_end = end
            if end == len(ids):
                break
    assert count == max(0, len(ids) - 1), "Missing or duplicated targets"
    return total_nll, count


def decoding_options(method):
    if method == "greedy":
        return {"do_sample": False, "num_beams": 1}
    if method == "beam":
        return {"do_sample": False, "num_beams": 3, "early_stopping": True, "length_penalty": 1.0}
    if method == "nucleus":
        return {"do_sample": True, "num_beams": 1, "temperature": 1.0, "top_p": 0.9, "top_k": 0}
    raise ValueError("Unknown decoding method")


def synchronize(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def load(spec, device, cache):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    options = {"revision": spec["revision"], "cache_dir": str(cache)}
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], **options)
    model = AutoModelForCausalLM.from_pretrained(spec["model"], torch_dtype=torch.float32, **options).to(device).eval()
    return tokenizer, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.json")
    p.add_argument("--output", help="Fresh result directory; defaults to results/full or results/quick")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--quick", action="store_true", help="Two examples, short outputs: execution check only")
    a = p.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    out = ROOT / (a.output or ("results/quick" if a.quick else "results/full"))
    if out.exists():
        p.error("Result directory already exists; choose a new --output")
    import torch
    import transformers
    from transformers import GenerationConfig, set_seed
    torch.set_num_threads(2)
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    documents = read_jsonl(ROOT / "data/lm_test.jsonl")
    prompts = read_jsonl(ROOT / "data/creative_test.jsonl")
    if a.quick:
        documents, prompts = documents[:2], prompts[:2]
    budget, warmups = (16, 1) if a.quick else (cfg["max_new_tokens"], cfg["warmups"])
    out.mkdir(parents=True)
    settings = {"status": "running", "quick_check": a.quick, "config": cfg,
                "device": device, "dtype": "float32", "batch_size": 1, "cpu_threads": 2,
                "hardware": torch.cuda.get_device_name() if device == "cuda" else platform.platform(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "max_new_tokens": budget, "warmups": warmups,
                "document_ids": [r["id"] for r in documents], "prompt_ids": [r["id"] for r in prompts],
                "data_hashes": {n: file_hash(ROOT / "data" / n) for n in ["lm_test.jsonl", "creative_test.jsonl"]}}
    save_json(out / "settings.json", settings)

    # Evaluation 1: ORIGINAL text. One PPL per model, not per decoding method.
    lm_results = []
    for spec in cfg["language_models"]:
        tokenizer, model = load(spec, device, ROOT / ".cache")
        if model.config.max_position_embeddings < 1024:
            raise ValueError("This protocol requires a context window of at least 1024")
        nll, tokens = 0.0, 0
        for i, row in enumerate(documents):
            ids = tokenizer.encode(row["prompt"] + " " + row["reference"], add_special_tokens=False, verbose=False)
            if a.quick:
                ids = ids[:128]
            loss, n = score_document(model, ids, device)
            nll, tokens = nll + loss, tokens + n
            print(f"PPL {spec['name']}: {i+1}/{len(documents)}", flush=True)
        lm_results.append({"model": spec["name"], "nll_nats_per_token": nll/tokens,
                           "perplexity": math.exp(nll/tokens), "scored_tokens": tokens,
                           "documents": len(documents), "quick_check": a.quick})
        write_csv(out / "lm_results.csv", lm_results)
        del model, tokenizer
        gc.collect()

    # Evaluation 2: generate stories from the SAME prompts under each decoder.
    tokenizer, model = load(cfg["generator"], device, ROOT / ".cache")
    if cfg["generator"].get("chat", True) and not tokenizer.chat_template:
        raise ValueError("Set generator.chat=false for a base LM without a chat template")

    @torch.inference_mode()
    def generate(row, generation):
        synchronize(device)
        start = time.perf_counter()
        text = row["prompt"]
        if cfg["generator"].get("chat", True):
            text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        length = inputs.input_ids.shape[1]
        if length + budget > model.config.max_position_embeddings:
            raise ValueError("Prompt plus generation budget exceeds context; do not silently truncate")
        output = model.generate(**inputs, generation_config=generation)[0, length:].tolist()
        synchronize(device)
        continuation = tokenizer.decode(output, skip_special_tokens=True)
        return {"id": row["id"], "prompt": row["prompt"], "continuation": continuation,
                "seconds": time.perf_counter()-start, "tokens": len(output),
                "hit_limit": len(output) == budget and output[-1] != tokenizer.eos_token_id}

    for method in ["greedy", "beam", "nucleus"]:
        generation = GenerationConfig(**decoding_options(method), max_new_tokens=budget, use_cache=True,
                                      eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
        for i in range(warmups):
            generate(prompts[i % len(prompts)], generation)
        seeds = cfg["seeds"] if method == "nucleus" else [cfg["seeds"][0]]
        for seed in seeds:
            set_seed(seed)  # Warmups must not consume the recorded sampling stream.
            with (out / f"{method}_seed{seed}.jsonl").open("w", encoding="utf-8") as f:
                for i, row in enumerate(prompts):
                    result = {**generate(row, generation), "method": method, "seed": seed}
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{method}, seed {seed}: {i+1}/{len(prompts)}", flush=True)
    settings["status"] = "complete"
    save_json(out / "settings.json", settings)
    print(f"Finished. Next: python evaluate.py --results {out}")


if __name__ == "__main__":
    main()
