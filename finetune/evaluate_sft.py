"""微调后Qwen2.5-3B的贪心解码与对话级评分。

用法：
    python finetune/evaluate_sft.py \
        --data finetune/data/imcs_v2_sft \
        --mappings datasets/raw/mappings.json \
        --base /path/to/Qwen2.5-3B-Instruct \
        [--adapter outputs/qwen2.5-3b-imcs-v2-qlora/checkpoint-XXX] \
        --splits validation,test

不加 --adapter即评测基座模型的zero-shot。多进程分片时每卡起一份并传
--rank/--world，最后用 --score-only合并各rank文件并计算指标。
"""

import argparse
import json
import re
import time
from pathlib import Path


def parse_output(text, vocab):
    for match in re.finditer(r"\{[\s\S]*\}", text):
        try:
            obj = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
            continue
        result = {}
        for row in obj["items"]:
            if isinstance(row, dict) and row.get("symptom") in vocab and str(row.get("status")) in {"0", "1", "2"}:
                result[row["symptom"]] = str(row["status"])
        return result
    return {}


def prf(p, g):
    common = len(p & g)
    precision = common / len(p) if p else (1.0 if not g else 0.0)
    recall = common / len(g) if g else (1.0 if not p else 0.0)
    f1 = 2 * common / (len(p) + len(g)) if p or g else 1.0
    return precision, recall, f1


def evaluate(rows):
    totals = {"pair": [0., 0., 0.], "symptom": [0., 0., 0.]}
    n_nonempty = tp = fp = fn = exact = 0
    class_counts = {s: [0, 0, 0] for s in ("0", "1", "2")}
    for row in rows:
        pred, gold = row["pred"], row["gold"]
        pair = prf(set(pred.items()), set(gold.items()))
        sym = prf(set(pred), set(gold))
        if pred == gold:
            exact += 1
        if gold:
            n_nonempty += 1
            for key, values in zip(("pair", "symptom"), (pair, sym)):
                totals[key] = [a + b for a, b in zip(totals[key], values)]
        ps, gs = set(pred.items()), set(gold.items())
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
        for status in class_counts:
            p = {name for name, value in pred.items() if value == status}
            g = {name for name, value in gold.items() if value == status}
            class_counts[status][0] += len(p & g)
            class_counts[status][1] += len(p - g)
            class_counts[status][2] += len(g - p)
    result = {"dialogues": len(rows), "nonempty_gold_dialogues": n_nonempty,
              "exact_match": exact, "exact_match_rate": exact / len(rows) if rows else 0.0}
    for name, values in totals.items():
        result[name + "_macro"] = {k: v / n_nonempty if n_nonempty else 0.
                                   for k, v in zip(("precision", "recall", "f1"), values)}
    result["pair_micro"] = {"precision": tp / (tp + fp) if tp + fp else 0.,
                            "recall": tp / (tp + fn) if tp + fn else 0.,
                            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.}
    result["status_f1"] = {s: 2 * a / (2 * a + b + c) if 2 * a + b + c else 0.
                           for s, (a, b, c) in class_counts.items()}
    return result


def prediction_files(out_dir, split, world):
    if world > 1:
        return [out_dir / f"predictions_{split}.rank{rank}.jsonl" for rank in range(world)]
    return [out_dir / f"predictions_{split}.jsonl"]


def score(args, out_dir, split, vocab):
    rows = []
    for path in prediction_files(out_dir, split, args.world):
        if path.exists():
            rows.extend(json.loads(line) for line in path.open(encoding="utf8") if line.strip())
    rows.sort(key=lambda row: row["id"])
    metrics = evaluate(rows)
    metrics["invalid_or_empty_outputs"] = sum(not row["pred"] for row in rows)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"split": split, "metrics": metrics}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="directory holding {split}.jsonl from prepare_sft.py")
    parser.add_argument("--mappings", required=True, help="mappings.json providing the controlled vocabulary")
    parser.add_argument("--base", required=True, help="path to Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory; omit for base-model zero-shot")
    parser.add_argument("--out", default=None, help="defaults to --data")
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    data, out_dir = Path(args.data), Path(args.out or args.data)
    vocab = set(json.loads(Path(args.mappings).read_text(encoding="utf8"))[0])
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())

    if args.score_only:
        for split in splits:
            score(args, out_dir, split, vocab)
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if args.adapter:
        from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, use_fast=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.base, trust_remote_code=True, quantization_config=quant,
                                                 torch_dtype=torch.float16, device_map={"": 0})
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    torch.manual_seed(42)

    start = time.time()
    for split in splits:
        records = [json.loads(line) for line in (data / f"{split}.jsonl").open(encoding="utf8")]
        path = prediction_files(out_dir, split, args.world)[0] if args.world == 1 else out_dir / f"predictions_{split}.rank{args.rank}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(line)["id"] for line in path.open(encoding="utf8") if line.strip()}
        with path.open("a", encoding="utf8") as handle:
            for index, row in enumerate(records):
                if index % args.world != args.rank or row["id"] in done:
                    continue
                prompt = row["conversations"][0]["value"]
                enc = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                    add_generation_prompt=True, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    generated = model.generate(enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                               pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
                answer = tokenizer.decode(generated[0, enc.shape[1]:], skip_special_tokens=True)
                gold_obj = json.loads(row["conversations"][1]["value"])
                gold = {item["symptom"]: str(item["status"]) for item in gold_obj.get("items", [])}
                handle.write(json.dumps({"id": row["id"], "pred": parse_output(answer, vocab),
                                         "gold": gold, "raw": answer}, ensure_ascii=False) + "\n")
                if (index + 1) % 25 == 0:
                    print(f"rank={args.rank} split={split} processed={index + 1}", flush=True)
    if args.world == 1:
        for split in splits:
            score(args, out_dir, split, vocab)
    (out_dir / "inference_runtime_seconds.txt").write_text(str(round(time.time() - start, 2)), encoding="utf8")


if __name__ == "__main__":
    main()
