import json
import os

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from embeddings.bge import BGE
from configs.datasets import add_dataset_argument, get_dataset, mappings_path, sr_path, vocab_path
from configs.model_config import DATA_DIR

BGE_RECALL_TOP_K = 40
BGE_RERANK_TOP_K = 20
BM25_TOP_K = 20


def _load_kb(dataset=None):
    kb_path = vocab_path(get_dataset(dataset))
    with open(kb_path, "r", encoding="utf-8") as fr:
        kb_data = [line.strip() for line in fr.readlines()]
    kb_corpus = [list(line) for line in kb_data]
    return kb_data, BM25Okapi(kb_corpus)


def _get_bm25_candidates(query, kb_data, bm25_model, top_k=BM25_TOP_K):
    doc_scores = bm25_model.get_scores(list(query))
    ranked = sorted(((i, score) for i, score in enumerate(doc_scores) if score > 0),
                    key=lambda x: x[1], reverse=True)
    return [kb_data[i] for i, _ in ranked[:top_k]]


def generate_candidate_data(data_path, output_path, split, recaller="bge", seen_syms=None, dataset=None):
    """根据指定的SR数据路径生成训练或排序评估候选文件。"""
    corpus_name = get_dataset(dataset).corpus_name
    if split not in {"train", "eval"}:
        raise ValueError("split 只能是 'train' 或 'eval'")
    seen_syms = seen_syms if seen_syms is not None else set()

    if recaller == "bge":
        bge = BGE()
        bge.encode_corpus_embeddings(corpus_name)
        bge.set_corpus_lst([corpus_name])
        bge.load_db()

        def candidates(query):
            _, indices = bge.search(query, top_k=BGE_RECALL_TOP_K)
            recalled = list(dict.fromkeys(bge.corpus[i] for i in indices))
            ranked, _ = bge.rerank(query=query, sentences=recalled, top_k=BGE_RERANK_TOP_K)
            return ranked
    elif recaller == "bm25":
        kb_data, bm25_model = _load_kb(dataset)

        def candidates(query):
            return _get_bm25_candidates(query, kb_data, bm25_model)
    else:
        raise ValueError(f"未知的召回器：{recaller}")

    with open(data_path, "r", encoding="utf8") as fr:
        data_list = json.load(fr)

    result = []
    for data in tqdm(data_list, desc=f"{recaller} {split}"):
        for sym, sym_norm in zip(data.get("symptom", []), data.get("symptom_norm", [])):
            if split == "train" and sym in seen_syms:
                continue
            if split == "train":
                seen_syms.add(sym)

            candidate_list = candidates(sym)
            coverage = sym_norm in candidate_list
            if split == "train":
                for candidate in candidate_list:
                    if candidate != sym_norm:
                        result.append({"id": data["id"], "text": sym, "normalized_result": candidate,
                                       "label": "0", "candidate_source": recaller, "gold_in_candidates": coverage})
                for _ in range(10):
                    result.append({"id": data["id"], "text": sym, "normalized_result": sym_norm,
                                   "label": "1", "candidate_source": recaller, "gold_in_candidates": coverage})
            else:
                result.append({"id": data["id"], "text": sym, "normalized_result": candidate_list,
                               "label": sym_norm, "candidate_source": recaller, "gold_in_candidates": coverage})

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=2)
    print(f"已生成候选数据（{recaller}，{split}）-> {output_path}")
    return result


def generate_cdn_data_bge(dataset=None):
    spec = get_dataset(dataset)
    seen_syms = set()
    for split, mode in (("train", "train"), ("dev", "eval")):
        generate_candidate_data(
            sr_path(spec, split),
            os.path.join(DATA_DIR, "norm", f"{spec.sr_prefix}_{split}_norm_candidates_bge.json"),
            mode, "bge", seen_syms, spec.dataset_id,
        )


def generate_cdn_data_bm25(dataset=None):
    spec = get_dataset(dataset)
    seen_syms = set()
    for split, mode in (("train", "train"), ("dev", "eval")):
        generate_candidate_data(
            sr_path(spec, split),
            os.path.join(DATA_DIR, "norm", f"{spec.sr_prefix}_{split}_norm_candidates_bm25.json"),
            mode, "bm25", seen_syms, spec.dataset_id,
        )


def generate_sym_norm(dataset=None):
    """按数据集词表写出BM25/BGE使用的受控词典文件。"""
    spec = get_dataset(dataset)
    with open(mappings_path(spec), "r", encoding="utf-8") as fr:
        sym2id, _, _, _, _, _ = json.load(fr)
    os.makedirs(os.path.dirname(vocab_path(spec)), exist_ok=True)
    with open(vocab_path(spec), "w", encoding="utf-8") as fw:
        for key in sym2id:
            fw.write(key + "\n")
    print(f"已生成 {spec.corpus_name} 词典 {vocab_path(spec)}（{len(sym2id)} 项）")


if __name__ == "__main__":
    import argparse

    from configs.datasets import add_dataset_argument

    parser = argparse.ArgumentParser(description="生成受控词典与归一化候选数据。")
    add_dataset_argument(parser)
    arguments = parser.parse_args()
    generate_sym_norm(arguments.dataset)
    generate_cdn_data_bge(arguments.dataset)
    generate_cdn_data_bm25(arguments.dataset)
