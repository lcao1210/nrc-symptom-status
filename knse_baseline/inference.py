"""KNSE端到端推理与LSSI/GSSI评测。

复用主实验的共享前端（GlobalPointer NER + BGE/BM25召回 + 标准化重排
checkpoint），仅将状态决策替换为KNSE的NLI模块——与论文3.2节的处理
一致（SER非研究重点），同时保证与主实验同一数据划分、同一聚合规则、
同一评测口径（utils.metrics）下可比。

输出格式与pipeline.inference.PipelineInference完全一致，因此对话级聚合
（aggregate_predictions）与全局评测（evaluate_global）无需修改即可复用。

用法示例见knse_baseline/run_inference.sh。
"""

import argparse
import json
import os
import sys

import torch
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.datasets import add_dataset_argument, vocab_path  # noqa: E402
from configs.model_config import DATA_DIR, get_model_path  # noqa: E402
from embeddings.bge import BGE  # noqa: E402
from knse_baseline.data_loader import KnseCollator  # noqa: E402
from knse_baseline.knowledge import load_knowledge_cache  # noqa: E402
from knse_baseline.model import KNSEModel, KnseHparams  # noqa: E402
from pipeline.inference import PipelineInference  # noqa: E402
from utils.seed import set_seed  # noqa: E402
from utils.tqdm_log import tqdm_log  # noqa: E402


class KnseInference(PipelineInference):
    def __init__(self, model_name, recaller, ner_checkpoint, norm_checkpoint, knse_checkpoint,
                 knowledge_cache_path="", hypothesis_term="norm", batch_size=32, **kwargs):
        super().__init__(model_name=model_name, recaller=recaller,
                         ner_checkpoint=ner_checkpoint, norm_checkpoint=norm_checkpoint,
                         clf_checkpoint=None, decoder="greedy", **kwargs)
        # PipelineInference.__init__只加载tokenizer与知识库；NER与标准化
        # 权重需显式build_model加载（KNSE替换状态分类器，故不加载clf）
        self.build_model(load_classifier=False)

        with open(os.path.join(knse_checkpoint, "knse_config.json"), "r", encoding="utf-8") as fr:
            meta = json.load(fr)
        self.knse_encoder_dir = get_model_path(meta["model_name"])

        hp = KnseHparams()
        hp.hypothesis_mode = meta["hypothesis_mode"]
        hp.prompt_a = int(meta["prompt_a"])
        hp.prompt_b = int(meta["prompt_b"])
        hp.hard_template = meta.get("hard_template", hp.hard_template)
        hp.max_length = int(meta.get("max_length", hp.max_length))
        hp.max_premise = int(meta.get("max_premise", hp.max_premise))
        hp.max_utterance = int(meta.get("max_utterance", hp.max_utterance))
        hp.max_turns = int(meta.get("max_turns", hp.max_turns))
        hp.max_hypothesis = int(meta.get("max_hypothesis", hp.max_hypothesis))
        hp.max_knowledge = int(meta.get("max_knowledge", hp.max_knowledge))
        self.hp = hp
        self.hypothesis_term = hypothesis_term  # norm=标准化名（默认），mention=原始提及
        self.batch_size = int(batch_size)

        cache_path = knowledge_cache_path or meta.get("knowledge_cache", "")
        self.knowledge_cache = load_knowledge_cache(cache_path)
        self.knse_tokenizer = AutoTokenizer.from_pretrained(self.knse_encoder_dir)
        self.knse_collator = KnseCollator(self.knse_tokenizer, hp, is_training=False)

        self.knse_model = KNSEModel(self.knse_encoder_dir, hp, sep_id=self.knse_tokenizer.sep_token_id)
        state = torch.load(os.path.join(knse_checkpoint, "pytorch_model.bin"), map_location=self.device)
        self.knse_model.load_state_dict(state)
        self.knse_model.to(self.device)
        self.knse_model.eval()
        print(f"KNSE 状态模块已加载：{knse_checkpoint}（{hp.hypothesis_mode} prompt，"
              f"知识缓存 {len(self.knowledge_cache)} 条）")

    def _load_kb(self):
        """多卡并行推理友好：语料向量缓存已存在时跳过全量重编码。

        父类的_load_kb每次启动都重编码整个词表并np.save到共享路径，
        多个seed进程同时启动会竞态写同一文件；缓存存在时改为直接只读加载。
        """
        corpus = self.spec.corpus_name
        npy_path = os.path.join(DATA_DIR, "norm", f"{corpus}.npy")
        if not os.path.exists(npy_path):
            super()._load_kb()
            return
        with open(vocab_path(self.spec), "r", encoding="utf-8") as fr:
            self.kb_data = [line.strip() for line in fr.readlines()]
        self.bm25_model = BM25Okapi([list(line) for line in self.kb_data])
        self.bge = BGE()
        self.bge.set_corpus_lst([corpus])
        self.bge.load_db()

    # ------------------------------------------------------------------
    # KNSE状态预测
    # ------------------------------------------------------------------
    def build_premise(self, data):
        """论文式5轮窗口：从pipeline上下文取中间max_turns轮，目标轮居中。

        pipeline输入的context为[SEP]连接、说话人标记的窗口文本（cwl-7），
        此处截取中间max_turns=5轮，与训练数据（prepare_knse.py）对齐。
        """
        speaker, sentence, context = data["speaker"], data["sentence"], data["context"]
        parts = [part.strip() for part in context.split("[SEP]")]
        radius = len(parts) // 2
        half = self.hp.max_turns // 2
        start = max(0, radius - half)
        window = parts[start: start + self.hp.max_turns]
        middle = radius - start
        if 0 <= middle < len(window):
            window[middle] = f"{speaker[0]}:{sentence}"
        return window

    @torch.no_grad()
    def knse_predict_batch(self, windows, terms):
        """批量返回每个(窗口utterances, term)的三分类softmax概率。"""
        if not windows:
            return []
        encoded = [self.knse_collator.encode_one(turns, term,
                                                 str(self.knowledge_cache.get(term, "")).strip())
                   for turns, term in zip(windows, terms)]
        spans = [item["token_spans"] for item in encoded]
        batch = {
            "input_ids": torch.tensor([item["input_ids"] for item in encoded], dtype=torch.long),
            "token_type_ids": torch.tensor([item["token_type_ids"] for item in encoded], dtype=torch.long),
            "attention_mask": torch.tensor([item["attention_mask"] for item in encoded], dtype=torch.long),
        }
        if self.hp.hypothesis_mode == "soft":
            batch["prompt_positions"] = torch.tensor([item["prompt_positions"] for item in encoded], dtype=torch.long)
        batch = {key: value.to(self.device) for key, value in batch.items()}
        probabilities = self.knse_model.predict_probs(token_spans=spans, **batch).detach().cpu().tolist()
        results = []
        for probs in probabilities:
            best = max(range(len(probs)), key=lambda index: probs[index])
            results.append((int(best), float(probs[best]), [float(value) for value in probs]))
        return results

    # ------------------------------------------------------------------
    # 端到端单句推理（输出结构复用父类约定）
    # ------------------------------------------------------------------
    def predict_one(self, data):
        id_, sentence_id = data["id"], data["sentence_id"]
        speaker, sentence, context = data["speaker"], data["sentence"], data["context"]

        ner_results = self.ner_predict(sentence, top_k=self.ner_top_k)["entities"]
        window = self.build_premise(data)
        premise = " [SEP] ".join(window)  # 仅用于输出记录的可读形式

        mentions = []
        knse_queries = []  # (mention引用,候选norm)
        for ner_result in ner_results:
            entity = ner_result["entity"]
            candidates = self.get_candidates(entity)
            norm_candidates = self.norm_predict([entity, candidates], top_k=1)
            mention = {
                "entity": entity,
                "start_position": ner_result["start_position"],
                "end_position": ner_result["end_position"],
                "ner_score": float(ner_result.get("ner_score", 0.5)),
                "candidates": [],
            }
            for norm_rank, norm_candidate in enumerate(norm_candidates, start=1):
                norm = norm_candidate["norm"]
                mention["candidates"].append({
                    "norm": norm,
                    "norm_score": float(norm_candidate["norm_score"]),
                    "norm_rank": int(norm_rank),
                })
                term = norm if self.hypothesis_term == "norm" else entity
                knse_queries.append((mention["candidates"][-1], term))
            mentions.append(mention)

        status_results = self.knse_predict_batch(
            [window] * len(knse_queries), [term for _, term in knse_queries]
        )
        for (candidate, _), (status, status_prob, status_probs) in zip(knse_queries, status_results):
            candidate["status"] = status
            candidate["status_prob"] = status_prob
            candidate["status_probs"] = status_probs

        norm_results, clf_results, prob_results, probs_results = [], [], [], []
        for mention in mentions:
            if not mention["candidates"]:
                continue
            selected = max(mention["candidates"], key=lambda item: item["norm_score"])
            norm_results.append(selected["norm"])
            clf_results.append(selected["status"])
            prob_results.append(selected["status_prob"])
            probs_results.append(selected["status_probs"])

        return {
            "id": id_, "sentence_id": sentence_id, "sentence": sentence,
            "speaker": speaker, "context": context,
            "ner": ner_results, "mentions": mentions, "premise": premise,
            "norm": norm_results, "clf": clf_results,
            "prob": prob_results, "probs": probs_results,
        }


def main():
    parser = argparse.ArgumentParser(description="KNSE 对比实验端到端推理与评测。")
    parser.add_argument("--input", required=True, help="pipeline 句子级输入 json")
    parser.add_argument("--labels", required=True, help="对话级标签（sr json）")
    parser.add_argument("--local-labels", required=True, help="句子级标签（sr json）")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", choices=["bert", "medbert", "ehealth"], required=True)
    parser.add_argument("--recaller", choices=["bge", "bm25"], required=True)
    parser.add_argument("--aggregators", default="max_confidence",
                        help="对话级聚合规则，逗号分隔：max_confidence,latest_mention,majority_vote,mean_probability")
    parser.add_argument("--ner-checkpoint", required=True)
    parser.add_argument("--norm-checkpoint", required=True)
    parser.add_argument("--knse-checkpoint", required=True)
    parser.add_argument("--knowledge-cache", default="")
    parser.add_argument("--hypothesis-term", choices=["norm", "mention"], default="norm")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ner-top-k", type=int, default=None)
    parser.add_argument("--include-empty-gold", action="store_true")
    add_dataset_argument(parser)
    args = parser.parse_args()

    set_seed()
    with open(args.input, "r", encoding="utf8") as fr:
        test_data = json.load(fr)

    pipeline = KnseInference(
        model_name=args.model, recaller=args.recaller,
        ner_checkpoint=args.ner_checkpoint, norm_checkpoint=args.norm_checkpoint,
        knse_checkpoint=args.knse_checkpoint,
        knowledge_cache_path=args.knowledge_cache,
        hypothesis_term=args.hypothesis_term,
        batch_size=args.batch_size, ner_top_k=args.ner_top_k,
        dataset=args.dataset,
    )
    result_lst = pipeline.predict(test_data)

    for aggregator in [item.strip() for item in args.aggregators.split(",") if item.strip()]:
        print(f"===== 聚合规则：{aggregator} =====")
        pipeline.evaluate(result_lst, args.labels, args.local_labels, args.output_dir,
                          args.run_name, aggregator, not args.include_empty_gold)


if __name__ == "__main__":
    main()
