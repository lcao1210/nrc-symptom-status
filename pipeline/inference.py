import json
import os
from collections import defaultdict

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from utils.tqdm_log import tqdm_log
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from configs.datasets import add_dataset_argument, get_dataset, mappings_path, vocab_path
from configs.model_config import get_model_path, PipelineHparams as hp
from embeddings.bge import BGE
from models.ner.globalpointer.model import EffiGlobalPointer
from utils.context import compact_context_parts
from utils.device import get_device, to_device
from utils.metrics import aggregate_predictions, evaluate_global, evaluate_local, nrc_diagnostics
from pipeline.nrc import decode_dialogue


class PipelineInference:
    def __init__(self, model_name, recaller, ner_checkpoint, norm_checkpoint, clf_checkpoint=None,
                 decoder="greedy", ner_top_k=None, dataset=None):
        self.model_name = model_name
        self.recaller = recaller
        self.spec = get_dataset(dataset)
        if decoder not in {"greedy", "nrc"}:
            raise ValueError(f"Unknown decoder: {decoder}")
        self.decoder = decoder
        self.ner_top_k = int(ner_top_k if ner_top_k is not None else getattr(hp, "ner_top_k", 5))
        self.device = get_device()

        pretrained = get_model_path(self.model_name)
        self.norm_tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.clf_tokenizer = AutoTokenizer.from_pretrained(pretrained)

        self.ner_model_dir = ner_checkpoint
        self.ner_tokenizer = AutoTokenizer.from_pretrained(self.ner_model_dir)
        self.norm_model_dir = norm_checkpoint
        self.clf_model_dir = clf_checkpoint

        self._load_kb()
        self._load_mappings()

    def _load_kb(self):
        kb_path = vocab_path(self.spec)
        with open(kb_path, "r", encoding="utf-8") as fr:
            self.kb_data = [line.strip() for line in fr.readlines()]
        kb_corpus = [list(line.strip()) for line in self.kb_data]
        self.bm25_model = BM25Okapi(kb_corpus)
        if self.recaller == "bm25":
            return

        self.bge = BGE()
        self.bge.encode_corpus_embeddings(self.spec.corpus_name)
        self.bge.set_corpus_lst([self.spec.corpus_name])
        self.bge.load_db()

    def _load_mappings(self):
        with open(mappings_path(self.spec), "r", encoding="utf8") as fr:
            self.symptom_norm_dict, _, _, _, _, _ = json.load(fr)

    def collate_fn(self, data, task):
        if task == "ner":
            return self.ner_tokenizer(data, truncation=True, return_offsets_mapping=True, max_length=hp.ner_max_length)
        elif task == "norm":
            text, norm_lst = data[0], data[1]
            text_lst = [text] * len(norm_lst)
            return self.norm_tokenizer(
                text=text_lst, text_pair=norm_lst, return_tensors="pt", truncation=True, padding="max_length", max_length=hp.norm_max_length
            )
        elif task == "clf":
            return self.clf_tokenizer(text=data, truncation=True, return_tensors="pt", padding="max_length", max_length=hp.clf_max_length)

    def build_model(self, load_classifier=True):
        with open(os.path.join(self.ner_model_dir, "gp_config.json"), "r", encoding="utf8") as fr:
            gp_config = json.load(fr)
        ner_config = AutoConfig.from_pretrained(self.ner_model_dir)
        ner_encoder = AutoModel.from_config(config=ner_config)
        self.ner_model = EffiGlobalPointer(ner_encoder, gp_config["ent_type_size"], gp_config["inner_dim"])
        self.ner_model.load_state_dict(torch.load(os.path.join(self.ner_model_dir, "pytorch_model.bin"), map_location=self.device))
        self.ner_model.to(self.device)
        self.ner_model.eval()

        self.norm_model = AutoModelForSequenceClassification.from_pretrained(self.norm_model_dir)
        self.norm_model.to(self.device)
        self.norm_model.eval()

        if load_classifier:
            if not self.clf_model_dir:
                raise ValueError("A classifier checkpoint is required when load_classifier=True")
            self.clf_model = AutoModelForSequenceClassification.from_pretrained(self.clf_model_dir, num_labels=hp.clf_num_labels)
            self.clf_model.to(self.device)
            self.clf_model.eval()

    def ner_predict(self, data, top_k=None):
        with torch.no_grad():
            encoder_txt = self.collate_fn(data, "ner")
            token2char_span_mapping = encoder_txt["offset_mapping"]
            new_span, entities = [], []
            for i in token2char_span_mapping:
                if i[0] == i[1]:
                    new_span.append([])
                elif i[0] + 1 == i[1]:
                    new_span.append([i[0]])
                else:
                    new_span.append([i[0], i[-1] - 1])

            input_ids = torch.tensor(encoder_txt["input_ids"]).long().unsqueeze(0).to(self.device)
            token_type_ids = torch.tensor(encoder_txt["token_type_ids"]).unsqueeze(0).to(self.device)
            attention_mask = torch.tensor(encoder_txt["attention_mask"]).unsqueeze(0).to(self.device)
            scores = self.ner_model(input_ids, attention_mask, token_type_ids)[0].data.cpu().numpy()
            scores[:, [0, -1]] -= np.inf
            scores[:, :, [0, -1]] -= np.inf

            span_candidates = []
            for elem, start, end in zip(*np.where(scores > 0)):
                if not new_span[start] or not new_span[end]:
                    continue
                _entity = {
                    "start_position": new_span[start][0],
                    "end_position": new_span[end][-1],
                    "entity": data[new_span[start][0] : new_span[end][-1] + 1],
                    "ner_score": float(1.0 / (1.0 + np.exp(-np.clip(scores[elem, start, end], -40, 40)))),
                }
                if 0 < len(_entity["entity"]) <= 20:
                    span_candidates.append(_entity)
            span_candidates.sort(key=lambda item: (item["ner_score"], -item["start_position"], -item["end_position"]), reverse=True)
            seen = set()
            for entity in span_candidates:
                key = (entity["start_position"], entity["end_position"])
                if key not in seen:
                    entities.append(entity)
                    seen.add(key)
                if top_k and len(entities) >= int(top_k):
                    break
            return {"text": data, "entities": entities}

    def norm_predict(self, data, top_k=1):
        if not data[1]:
            return []
        with torch.no_grad():
            data_lst = self.collate_fn(data, "norm")
            data_lst = to_device(data_lst, self.device)
            logits = self.norm_model(**data_lst).logits
            probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            ranked = sorted(zip(data[1], probabilities), key=lambda item: item[1], reverse=True)
            limit = max(1, int(top_k))
            return [{"norm": str(candidate), "norm_score": float(score)} for candidate, score in ranked[:limit]]

    def clf_predict(self, data):
        with torch.no_grad():
            encoder_txt = self.collate_fn(data, "clf")
            encoder_txt = to_device(encoder_txt, self.device)
            logits = self.clf_model(**encoder_txt).logits
            probabilities = torch.softmax(logits, dim=1).tolist()[0]
            result = int(np.argmax(probabilities))
            return result, float(probabilities[result]), probabilities

    def get_candidates(self, data):
        if self.recaller == "bm25":
            tokenized_query = list(data)
            doc_scores = self.bm25_model.get_scores(tokenized_query)
            doc_scores = sorted(((i, score) for i, score in enumerate(doc_scores) if score > 0),
                                key=lambda x: x[1], reverse=True)
            return [self.kb_data[i] for i, _ in doc_scores[: hp.reranker_top_k]]
        else:
            res_distance, res_index = self.bge.search(data, top_k=hp.recaller_top_k)
            search_result = list(dict.fromkeys([self.bge.corpus[i] for i in res_index]))
            rerank_result, _ = self.bge.rerank(query=data, sentences=search_result, top_k=hp.reranker_top_k)
            return rerank_result

    def predict_one(self, data):
        id_, sentence_id = data["id"], data["sentence_id"]
        speaker, sentence, context = data["speaker"], data["sentence"], data["context"]

        # 上游单候选：每个span一个规范化候选，每个候选取argmax状态。
        # NRC解码器让这唯一候选与null节点竞争；greedy则无条件保留它。
        ner_results = self.ner_predict(sentence, top_k=self.ner_top_k)["entities"]
        mentions = []
        for ner_result in ner_results:
            entity = ner_result["entity"]
            candidates = self.get_candidates(entity)
            norm_candidates = self.norm_predict([entity, candidates], top_k=1)
            mention_candidates = []
            for norm_rank, norm_candidate in enumerate(norm_candidates, start=1):
                norm = norm_candidate["norm"]
                l_range, r_range = int(ner_result["start_position"]), int(ner_result["end_position"] + 1)
                _sentence = f"{speaker[0]}:{sentence[:l_range]}${entity}|{norm}${sentence[r_range:]}"
                context_lst = context.split("[SEP]")
                context_lst[len(context_lst) // 2] = _sentence
                new_context = compact_context_parts(context_lst, len(context_lst) // 2)
                clf_result, clf_prob, clf_probs = self.clf_predict(new_context)
                mention_candidates.append({
                    "norm": norm,
                    "norm_score": float(norm_candidate["norm_score"]),
                    "norm_rank": int(norm_rank),
                    "status": int(clf_result),
                    "status_prob": float(clf_prob),
                    "status_probs": [float(value) for value in clf_probs],
                })
            mentions.append({
                "entity": entity,
                "start_position": ner_result["start_position"],
                "end_position": ner_result["end_position"],
                "ner_score": float(ner_result.get("ner_score", 0.5)),
                "candidates": mention_candidates,
            })

        # 保留旧版greedy字段，使现有评测代码无需改动即可复用。
        # NRC消费信息更全的``mentions``字段。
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
            "id": id_,
            "sentence_id": sentence_id,
            "sentence": sentence,
            "speaker": speaker,
            "context": context,
            "ner": ner_results,
            "mentions": mentions,
            "norm": norm_results,
            "clf": clf_results,
            "prob": prob_results,
            "probs": probs_results,
        }

    def predict(self, test_data):
        result_lst = []
        for data in tqdm_log(test_data):
            result_lst.append(self.predict_one(data))
        if self.decoder == "nrc":
            grouped = defaultdict(list)
            for result in result_lst:
                item = dict(result)
                grouped[str(result["id"])].append(item)
            decoded_by_key = {}
            for dialogue_id, turns in grouped.items():
                turns.sort(key=lambda item: int(item.get("sentence_id", 0)))
                for turn_index, turn in enumerate(turns):
                    turn["turn_index"] = turn_index
                decoded_turns, _ = decode_dialogue(
                    turns,
                    decoder_name=self.decoder,
                )
                for turn in decoded_turns:
                    decoded_by_key[(dialogue_id, str(turn["sentence_id"]))] = turn
            offsets = defaultdict(int)
            result_lst = []
            for original in [item for item in test_data]:
                dialogue_id = str(original["id"])
                key = (dialogue_id, str(original["sentence_id"]))
                result_lst.append(decoded_by_key[key])
                offsets[dialogue_id] += 1
        return result_lst

    def evaluate(self, result_lst, label_path, local_label_path, output_dir, run_name, aggregator, skip_empty_gold=True):
        model_tag = run_name
        os.makedirs(output_dir, exist_ok=True)

        local_path = os.path.join(output_dir, f"local_{model_tag}.json")
        with open(local_path, "w", encoding="utf8") as fw:
            json.dump(result_lst, fw, ensure_ascii=False, indent=4)

        with open(local_label_path, "r", encoding="utf8") as fr:
            label_data = json.load(fr)

        p, r, f1 = evaluate_local(result_lst, label_data, self.symptom_norm_dict)
        print(f"local metrics - precision: {p:.4f}, recall: {r:.4f}, F1: {f1:.4f}")

        global_result = aggregate_predictions(result_lst, strategy=aggregator)
        global_path = os.path.join(output_dir, f"global_{model_tag}_{aggregator}.json")
        with open(global_path, "w", encoding="utf8") as fw:
            json.dump(global_result, fw, ensure_ascii=False, indent=4)

        with open(label_path, "r", encoding="utf8") as fr:
            raw_labels = json.load(fr)

        scores = evaluate_global(global_result, raw_labels, self.symptom_norm_dict, skip_empty_gold=skip_empty_gold)
        metric_names = {
            "symptom_status": "symptom-status metrics",
            "symptom_only": "symptom-only metrics",
            "confusion_matrix": "confusion matrix",
            "status_confusion_labels": "status confusion labels",
            "unmatched_gold_symptoms": "unmatched gold symptoms",
            "spurious_predicted_symptoms": "spurious predicted symptoms",
            "skip_empty_gold": "skip empty-gold dialogues",
            "n_dialogues": "number of dialogues",
            "nonempty_gold_dialogues": "non-empty-gold dialogues",
            "excluded_empty_gold_dialogues": "excluded empty-gold dialogues",
        }
        for key, vals in scores.items():
            display_name = metric_names.get(key, key)
            if isinstance(vals, dict):
                print(f"{display_name} - precision: {vals['precision']:.4f}, recall: {vals['recall']:.4f}, F1: {vals['f1']:.4f}")
            else:
                print(f"{display_name}:\n{vals}")
        metrics_path = os.path.join(output_dir, f"metrics_{model_tag}_{aggregator}.json")
        local_empty_gold = sum(not data.get("symptom_norm") for data in label_data)
        with open(metrics_path, "w", encoding="utf8") as fw:
            json.dump({"local": {"precision": p, "recall": r, "f1": f1,
                                  "n_utterances": len(label_data),
                                  "nonempty_gold_utterances": len(label_data) - local_empty_gold,
                                  "excluded_empty_gold_utterances": local_empty_gold},
                       "global": scores,
                       "decoder": self.decoder,
                       "nrc": nrc_diagnostics(result_lst),
                       "decoder_parameters": {
                           "ner_top_k": self.ner_top_k,
                           "use_nrc": self.decoder == "nrc",
                       },
                       "aggregator": aggregator, "aggregation_threshold": 0.5,
                       "label_path": label_path}, fw, ensure_ascii=False, indent=2)
        return {"local_path": local_path, "global_path": global_path, "metrics_path": metrics_path, "scores": scores}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="使用显式指定的数据和 checkpoint 运行一次三阶段 pipeline。")
    parser.add_argument("--input", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--local-labels", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", choices=["bert", "medbert", "ehealth"], required=True)
    parser.add_argument("--recaller", choices=["bge", "bm25"], required=True)
    parser.add_argument("--aggregator", choices=["max_confidence", "latest_mention", "majority_vote", "mean_probability"], required=True)
    parser.add_argument("--ner-checkpoint", required=True)
    parser.add_argument("--norm-checkpoint", required=True)
    parser.add_argument("--clf-checkpoint", required=True)
    parser.add_argument("--decoder", choices=["greedy", "nrc"], default="greedy",
                        help="解码策略；greedy 直接保留 span 预测，nrc 让 null 节点参与竞争以拒绝弱证据 span")
    parser.add_argument("--ner-top-k", type=int, default=None)
    add_dataset_argument(parser)
    parser.add_argument("--include-empty-gold", action="store_true",
                        help="在对话级指标中纳入没有标准症状的对话。")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf8") as fr:
        test_data = json.load(fr)

    pipeline = PipelineInference(model_name=args.model, recaller=args.recaller,
                                 ner_checkpoint=args.ner_checkpoint, norm_checkpoint=args.norm_checkpoint,
                                 clf_checkpoint=args.clf_checkpoint,
                                 decoder=args.decoder,
                                 ner_top_k=args.ner_top_k, dataset=args.dataset)
    pipeline.build_model()
    result_lst = pipeline.predict(test_data)
    pipeline.evaluate(result_lst, args.labels, args.local_labels, args.output_dir, args.run_name,
                      args.aggregator, not args.include_empty_gold)
