"""Summarize generation diagnostics and prepare/read a blinded quality-rating sheet."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import re
import statistics as st
from run import read_jsonl, save_json, write_csv


def words(text):
    return re.findall(r"\b\w+(?:['’]\w+)*\b", text.lower())


def trigrams(text):
    tokens = words(text)
    return [tuple(tokens[i:i+3]) for i in range(len(tokens)-2)]


def repetition(text):
    grams = trigrams(text)
    return 1-len(set(grams))/len(grams) if grams else 0.0


def diversity(runs):
    if len(runs) < 2:
        return None
    distances = []
    maps = [{r["id"]: set(trigrams(r["continuation"])) for r in run} for run in runs]
    for identifier in maps[0]:
        for a, b in itertools.combinations(maps, 2):
            x, y = a[identifier], b[identifier]
            if x and y:
                distances.append(1-len(x & y)/len(x | y))
    return st.mean(distances) if distances else None


def evaluate(folder):
    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text())
    if settings["status"] != "complete":
        raise ValueError("Run is incomplete")
    groups, expected_prompts = {}, None
    for path in sorted(folder.glob("*_seed*.jsonl")):
        rows = read_jsonl(path)
        prompts = {r["id"]: r["prompt"] for r in rows}
        if sorted(prompts) != sorted(settings["prompt_ids"]):
            raise ValueError("Missing or extra prompt IDs")
        if expected_prompts is not None and prompts != expected_prompts:
            raise ValueError("Methods must receive identical prompts")
        expected_prompts = prompts
        method, seed = rows[0]["method"], rows[0]["seed"]
        if any(r["method"] != method or r["seed"] != seed for r in rows):
            raise ValueError("Use one file per method and seed")
        runs = groups.setdefault(method, [])
        if any(run[0]["seed"] == seed for run in runs):
            raise ValueError("Duplicate run seed")
        runs.append(rows)
    if not groups:
        raise ValueError("No generated outputs found")

    # Create the rating sheet once. Later evaluations preserve all entered ratings.
    rating_path, key_path = folder / "human_ratings.csv", folder / "private_key.json"
    if not rating_path.exists() and not key_path.exists():
        ids = random.Random(42).sample(sorted(expected_prompts), min(30, len(expected_prompts)))
        items = []
        for method, runs in sorted(groups.items()):
            primary = min(runs, key=lambda run: run[0]["seed"])
            for row in primary:
                if row["id"] in ids:
                    items.append((method, row))
        random.Random(42).shuffle(items)
        key, ratings = {}, []
        for i, (method, row) in enumerate(items):
            item = f"R{i:03d}"
            key[item] = {"method": method, "prompt_id": row["id"], "response": row["continuation"]}
            ratings.append({"item": item, "prompt": row["prompt"], "response": row["continuation"],
                            "relevance_1_to_5": "", "coherence_1_to_5": ""})
        write_csv(rating_path, ratings)
        save_json(key_path, key)
    if not rating_path.exists() or not key_path.exists():
        raise ValueError("Both rating sheet and private key must be present")
    key = json.loads(key_path.read_text())
    current = {method: {r["id"]: r["continuation"] for r in min(runs, key=lambda run: run[0]["seed"])}
               for method, runs in groups.items()}
    if len(key) != len(groups) * min(30, len(expected_prompts)) or any(
            current.get(info["method"], {}).get(info["prompt_id"]) != info["response"] for info in key.values()):
        raise ValueError("Methods or outputs changed; use a fresh results directory for new ratings")
    with rating_path.open(encoding="utf-8", newline="") as f:
        ratings = list(csv.DictReader(f))
    if len(ratings) != len(key) or {r["item"] for r in ratings} != set(key):
        raise ValueError("Rating rows were removed or duplicated")
    human = {}
    for row in ratings:
        info = key[row["item"]]
        if row["response"] != info["response"]:
            raise ValueError("Response text in rating sheet changed")
        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            if row[col].strip():
                value = int(row[col])
                if value not in range(1, 6):
                    raise ValueError("Use integer ratings from 1 to 5")
                human.setdefault(info["method"], {}).setdefault(col, []).append(value)

    summary = []
    for method, runs in sorted(groups.items()):
        row = {"method": method, "prompts": len(runs[0]), "seeds": len(runs), "quick_check": settings["quick_check"]}
        for name, measure in [("seconds", lambda r: r["seconds"]), ("words", lambda r: len(words(r["continuation"]))),
                              ("repetition", lambda r: repetition(r["continuation"]))]:
            values = [st.mean(measure(r) for r in run) for run in runs]
            row[name] = st.mean(values)
            row[name + "_seed_sd"] = st.stdev(values) if len(values) > 1 else None
        row["diversity"] = diversity(runs)
        row["hit_token_limit_fraction"] = st.mean(r["hit_limit"] for run in runs for r in run)
        row["empty_outputs"] = sum(not r["continuation"].strip() for run in runs for r in run)
        for col in ["relevance_1_to_5", "coherence_1_to_5"]:
            values = human.get(method, {}).get(col, [])
            row[col] = st.mean(values) if values else None
            row[col + "_rated_count"] = len(values)
        summary.append(row)
    write_csv(folder / "generation_results.csv", summary)
    print(f"Saved generation_results.csv and human_ratings.csv in {folder}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results/full")
    evaluate(p.parse_args().results)
