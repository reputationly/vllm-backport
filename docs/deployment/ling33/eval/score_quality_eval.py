#!/usr/bin/env python3
"""Score fixed GSM8K/IFEval response JSONL files.

For IFEval, this uses the public google-research/instruction_following_eval
strict checker copied under ifeval_ref/ (Apache-2.0).  Its dependencies
(absl-py, langdetect, immutabledict) must be importable; see README.md.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


def norm_number(value):
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if not s:
        return None
    try:
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return float(s)
    except ValueError:
        return None


def last_number(text):
    if not text:
        return None
    hits = re.findall(r"-?\d+(?:\.\d+)?", text)
    return hits[-1] if hits else None


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def score_gsm8k(response_path, input_path):
    inputs = {x["id"]: x for x in load_jsonl(input_path)}
    rows = load_jsonl(response_path)
    correct = 0
    for row in rows:
        predicted = last_number(row.get("content") or "")
        gold = inputs[row["id"]]["gold"]
        if norm_number(predicted) is not None and norm_number(predicted) == norm_number(gold):
            correct += 1
        row["prediction"] = predicted
        row["gold"] = gold
        row["correct"] = norm_number(predicted) is not None and norm_number(predicted) == norm_number(gold)
    out = {
        "dataset": "gsm8k",
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "errors": sum(1 for r in rows if r.get("error")),
    }
    return out, rows


def score_ifeval(response_path, input_path):
    # The checkout under ifeval_ref/ is a namespace package.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ifeval_ref"))
    from instruction_following_eval import evaluation_lib
    from instruction_following_eval import instructions_registry

    inputs = {x["key"]: x for x in load_jsonl(input_path)}
    rows = load_jsonl(response_path)
    by_key = {int(r["id"]): r for r in rows if r.get("id") is not None and not r.get("error")}
    outputs = []
    for key in sorted(by_key):
        if key not in inputs:
            continue
        item = inputs[key]
        inp = evaluation_lib.InputExample(
            key=key,
            instruction_id_list=item["instruction_id_list"],
            prompt=item["prompt"],
            kwargs=item["kwargs"],
        )
        output_obj = evaluation_lib.test_instruction_following_strict(
            inp, {inp.prompt: by_key[key].get("content") or ""}
        )
        outputs.append(output_obj)
    by_id = Counter()
    ok_id = Counter()
    prompt_ok = 0
    inst_ok = 0
    inst_total = 0
    for output_obj in outputs:
        prompt_ok += int(output_obj.follow_all_instructions)
        for iid, ok in zip(output_obj.instruction_id_list, output_obj.follow_instruction_list):
            base = iid.split(":")[0]
            by_id[base] += 1
            ok_id[base] += int(ok)
            inst_total += 1
            inst_ok += int(ok)
    summary = {
        "dataset": "ifeval",
        "n": len(outputs),
        "errors": sum(1 for r in rows if r.get("error")),
        "prompt_level_accuracy": prompt_ok / len(outputs) if outputs else None,
        "instruction_level_accuracy": inst_ok / inst_total if inst_total else None,
        "per_instruction": {k: {"n": by_id[k], "ok": ok_id[k]} for k in sorted(by_id)},
    }
    rows2 = []
    for output_obj in outputs:
        rows2.append({
            "prompt": output_obj.prompt,  # preserve prompt in the detailed record
            "instruction_id_list": output_obj.instruction_id_list,
            "follow_all_instructions": output_obj.follow_all_instructions,
            "follow_instruction_list": output_obj.follow_instruction_list,
        })
    return summary, rows2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "ifeval"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--detail-out", default=None)
    args = ap.parse_args()
    fn = score_gsm8k if args.dataset == "gsm8k" else score_ifeval
    summary, rows = fn(args.responses, args.input)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if args.detail_out:
        with open(args.detail_out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
