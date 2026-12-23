"""批量生成KNSE所需的症状知识缓存。

对受控词表中的每个标准化症状名，调用OpenAI兼容接口，使用论文中的问题
模板"请简要描述……这一症状"生成一句话知识描述，并缓存到
knse_baseline/knowledge_cache.json（imcs-v2；其余数据集为knowledge_cache_<dataset>.json）。
支持断点续跑：已缓存的条目直接跳过。

LLM服务通过三个环境变量配置（LLM_API_URL / LLM_API_KEY / LLM_MODEL），
优先取shell已导出的值，其次是configs/experiment.env（由dotenv自动加载），
最后是代码内默认值（本地OpenAI兼容服务）。

用法（在项目根目录执行）：
    python knse_baseline/build_knowledge.py \
        --output knse_baseline/knowledge_cache.json
"""

import argparse
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.datasets import add_dataset_argument, get_dataset, mappings_path, vocab_path  # noqa: E402

DEFAULT_PROMPT = "请用一句话简要描述“{term}”这一症状的典型表现。"


def load_vocabulary(vocab_file=None, dataset=None):
    """优先读取该数据集的受控词典文件，缺失时退回它的mappings.json。"""
    spec = get_dataset(dataset)
    vocab_file = vocab_file or vocab_path(spec)
    if os.path.exists(vocab_file):
        with open(vocab_file, "r", encoding="utf-8") as fr:
            return [line.strip() for line in fr if line.strip()]

    mappings_file = str(mappings_path(spec))
    if not os.path.exists(mappings_file):
        raise FileNotFoundError(
            f"未找到受控词表：{vocab_file} 与 {mappings_file} 均不存在。"
            "请先运行 python -m data.experiment 生成该数据集的词典文件。"
        )
    with open(mappings_file, "r", encoding="utf8") as fr:
        symptom_norm_dict = json.load(fr)[0]
    return list(symptom_norm_dict)


def query_llm(url, api_key, model, term, prompt_template, max_tokens, temperature, timeout):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一名医学信息学专家，回答简洁、客观。"},
            {"role": "user", "content": prompt_template.format(term=term)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def main():
    parser = argparse.ArgumentParser(description="通过 LLM 接口批量生成症状知识缓存。")
    parser.add_argument("--output", default=None,
                        help="缺省写 knse_baseline/knowledge_cache.json（imcs-v2），其余数据集加 _<dataset> 后缀")
    parser.add_argument("--vocab", default=None,
                        help="缺省按 --dataset 取 datasets/norm/<corpus_name>.txt")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="问题模板，必须包含 {term} 占位符")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retry", type=int, default=3)
    parser.add_argument("--retry-delay", type=int, default=5)
    add_dataset_argument(parser)
    args = parser.parse_args()
    spec = get_dataset(args.dataset)
    if args.output is None:
        suffix = "" if spec.dataset_id == "imcs-v2" else f"_{spec.dataset_id}"
        args.output = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"knowledge_cache{suffix}.json")

    if "{term}" not in args.prompt:
        raise ValueError("--prompt 模板必须包含 {term} 占位符")

    url = os.environ.get("LLM_API_URL", "http://localhost:8000/v1/chat/completions")
    api_key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-32B-Instruct")

    cache = {}
    if os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as fr:
            cache = json.load(fr)
        print(f"已加载现有缓存 {len(cache)} 条：{args.output}")

    terms = load_vocabulary(args.vocab, spec.dataset_id)
    print(f"词表共 {len(terms)} 项，接口：{url}，模型：{model}")

    for index, term in enumerate(terms, start=1):
        if term in cache and cache[term].strip():
            continue
        knowledge = ""
        for attempt in range(1, args.retry + 1):
            try:
                knowledge = query_llm(url, api_key, model, term, args.prompt,
                                      args.max_tokens, args.temperature, args.timeout)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[{index}/{len(terms)}] {term} 第 {attempt} 次请求失败：{exc}")
                if attempt < args.retry:
                    time.sleep(args.retry_delay)
        cache[term] = knowledge
        if index % 10 == 0 or index == len(terms):
            with open(args.output, "w", encoding="utf-8") as fw:
                json.dump(cache, fw, ensure_ascii=False, indent=2)
        print(f"[{index}/{len(terms)}] {term}: {knowledge[:60]}")
        time.sleep(0.2)

    with open(args.output, "w", encoding="utf-8") as fw:
        json.dump(cache, fw, ensure_ascii=False, indent=2)
    empty = [term for term in terms if not cache.get(term, "").strip()]
    print(f"完成：{args.output}，共 {len(cache)} 条，其中 {len(empty)} 条为空知识。")
    if empty:
        print("空知识条目（等价于论文 w/o knowledge 设置）：" + "、".join(empty[:20]))


if __name__ == "__main__":
    main()
