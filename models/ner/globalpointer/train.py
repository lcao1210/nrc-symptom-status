import json
import os

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer
from utils.tqdm_log import tqdm_log

from configs.model_config import NERHparams as hp, get_model_path
from models.ner.globalpointer.data_loader import EntDataset, load_data
from models.ner.globalpointer.model import EffiGlobalPointer
from utils.device import get_device, to_device
from utils.seed import set_seed


class Trainer:
    def __init__(self, model_name=None, model_num=""):
        set_seed()
        self.test_best = 0
        self.model_name = os.environ["MODEL_NAME"]
        self.model_num = model_num
        self.bert_model_path = get_model_path(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.bert_model_path)
        self.device = get_device()
        self.saved_model_dir = os.environ["CHECKPOINT_DIR"]
        os.makedirs(self.saved_model_dir, exist_ok=True)

    def load_data(self, train_path=None, eval_path=None):
        if train_path is None:
            train_path = os.environ["TRAIN_PATH"]
        if eval_path is None:
            eval_path = os.environ["VAL_PATH"]

        train_data = load_data(train_path)
        ner_train = EntDataset(train_data, tokenizer=self.tokenizer)
        self.ner_loader_train = DataLoader(ner_train, batch_size=hp.batch_size, collate_fn=ner_train.collate, shuffle=True)

        eval_limit = int(os.environ.get("EVAL_LIMIT", "0"))
        eval_data = load_data(eval_path)
        if eval_limit > 0:
            eval_data = eval_data[:eval_limit]
        self.eval_data = eval_data
        self.eval_gold_spans = sum(len(item) - 1 for item in eval_data)
        self.eval_dropped_spans = self.count_dropped_spans(eval_data)
        ner_evl = EntDataset(eval_data, tokenizer=self.tokenizer)
        self.ner_loader_evl = DataLoader(ner_evl, batch_size=hp.batch_size, collate_fn=ner_evl.collate, shuffle=False)

    def count_dropped_spans(self, data):
        dropped = 0
        for item in data:
            offsets = self.tokenizer(
                item[0], return_offsets_mapping=True, max_length=hp.max_len, truncation=True
            )["offset_mapping"]
            start_mapping = {span[0] for span in offsets if span != (0, 0)}
            end_mapping = {span[-1] - 1 for span in offsets if span != (0, 0)}
            dropped += sum(start not in start_mapping or end not in end_mapping for start, end, _ in item[1:])
        return dropped

    def set_optimizer(self):
        param_optimizer = list(self.model.named_parameters())
        param_optimizer = [n for n in param_optimizer if "pooler" not in n[0]]
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optimizer_grouped_parameters, lr=hp.lr)

    def build_model(self):
        encoder = AutoModel.from_pretrained(self.bert_model_path)
        self.model = EffiGlobalPointer(encoder, hp.ent_cls_num, 64)
        self.model = to_device(self.model, self.device)
        self.optimizer = self.set_optimizer()
        self.sche = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=hp.epochs)

    def multilabel_categorical_crossentropy(self, y_pred, y_true):
        y_pred = (1 - 2 * y_true) * y_pred
        y_pred_neg = y_pred - y_true * 1e12
        y_pred_pos = y_pred - (1 - y_true) * 1e12
        zeros = torch.zeros_like(y_pred[..., :1])
        y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
        y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
        neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
        pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
        return (neg_loss + pos_loss).mean()

    def loss_fun(self, y_true, y_pred):
        batch_size, ent_type_size = y_pred.shape[:2]
        y_true = y_true.reshape(batch_size * ent_type_size, -1)
        y_pred = y_pred.reshape(batch_size * ent_type_size, -1)
        return self.multilabel_categorical_crossentropy(y_true, y_pred)

    def get_pred_true_lst(self, raw_text_list, y_pred, y_true):
        pred_lst, true_lst = [], []
        y_pred = y_pred.data.cpu().numpy()
        y_true = y_true.data.cpu().numpy()
        pred = [(b, l, start, end) for b, l, start, end in zip(*np.where(y_pred > 0))]
        true = [(b, l, start, end) for b, l, start, end in zip(*np.where(y_true > 0))]

        for i in range(len(raw_text_list)):
            pred_BIO = ["O" for _ in raw_text_list[i]]
            true_BIO = ["O" for _ in raw_text_list[i]]
            token2char_span_mapping = self.tokenizer(
                raw_text_list[i], truncation=True, return_offsets_mapping=True, max_length=500
            )["offset_mapping"]
            new_span = []
            for j in token2char_span_mapping:
                if j[0] == j[1]:
                    new_span.append([])
                elif j[0] + 1 == j[1]:
                    new_span.append([j[0]])
                else:
                    new_span.append([j[0], j[-1] - 1])

            for b, l, start, end in pred:
                if b == i and new_span[start] and new_span[end]:
                    sp, ep = new_span[start][0], new_span[end][-1]
                    if "O" in pred_BIO[sp : ep + 1]:
                        pred_BIO[sp] = "B"
                        for idx in range(sp + 1, ep + 1):
                            pred_BIO[idx] = "I"
            for b, l, start, end in true:
                if b == i and new_span[start] and new_span[end]:
                    sp, ep = new_span[start][0], new_span[end][-1]
                    true_BIO[sp] = "B"
                    for idx in range(sp + 1, ep + 1):
                        true_BIO[idx] = "I"
            pred_lst.extend(pred_BIO)
            true_lst.extend(true_BIO)

        return pred_lst, true_lst

    def train(self):
        self.model.train()
        for eo in range(hp.epochs):
            print(f"Epoch {eo + 1}")
            batch_iterator = tqdm_log(self.ner_loader_train)
            for idx, batch in enumerate(batch_iterator):
                raw_text_list, input_ids, attention_mask, segment_ids, labels = batch
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                segment_ids = segment_ids.to(self.device)
                labels = labels.to(self.device)
                logits = self.model(input_ids, attention_mask, segment_ids)
                loss = self.loss_fun(logits, labels) / hp.grad_step
                loss.backward()

                if (idx + 1) % hp.grad_step == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                if (idx + 1) % hp.eval_step == 0:
                    batch_iterator.set_description("eval...")
                    self.test()

                decs = f"loss:{loss.item():.4f}, best:{self.test_best:.4f}"
                batch_iterator.set_description(decs)
            self.sche.step()

    def test(self, save_best=True):
        with torch.no_grad():
            predicted_spans, gold_spans = set(), set()
            bio_pred_lst, bio_true_lst = [], []
            sample_offset = 0
            self.model.eval()
            for batch in self.ner_loader_evl:
                raw_text_list, input_ids, attention_mask, segment_ids, labels = batch
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                segment_ids = segment_ids.to(self.device)
                labels = labels.to(self.device)
                logits_tensor = self.model(input_ids, attention_mask, segment_ids)
                logits = logits_tensor.data.cpu().numpy()
                targets = labels.data.cpu().numpy()
                lengths = attention_mask.sum(dim=1).long().tolist()
                for batch_index, length in enumerate(lengths):
                    # 忽略特殊符号和padding；跨度以token边界定义。
                    for _, _, start, end in zip(*np.where(logits[batch_index:batch_index + 1] > 0)):
                        if 0 < start < length - 1 and 0 < end < length - 1:
                            predicted_spans.add((sample_offset + batch_index, start, end))
                    for _, _, start, end in zip(*np.where(targets[batch_index:batch_index + 1] > 0)):
                        if 0 < start < length - 1 and 0 < end < length - 1:
                            gold_spans.add((sample_offset + batch_index, start, end))
                batch_bio_pred, batch_bio_true = self.get_pred_true_lst(
                    raw_text_list, logits_tensor, labels
                )
                bio_pred_lst.extend(batch_bio_pred)
                bio_true_lst.extend(batch_bio_true)
                sample_offset += len(lengths)

            tp = len(predicted_spans & gold_spans)
            precision = tp / len(predicted_spans) if predicted_spans else 0.0
            # 被tokenizer截断的跨度属于漏检，不应静默丢弃对应的标准答案标签。
            gold_span_count = self.eval_gold_spans
            recall = tp / gold_span_count if gold_span_count else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            bio_precision = precision_score(
                bio_true_lst, bio_pred_lst, labels=["O", "B", "I"],
                average="macro", zero_division=0,
            )
            bio_recall = recall_score(
                bio_true_lst, bio_pred_lst, labels=["O", "B", "I"],
                average="macro", zero_division=0,
            )
            bio_f1 = f1_score(
                bio_true_lst, bio_pred_lst, labels=["O", "B", "I"],
                average="macro", zero_division=0,
            )
            print(f"exact-span precision: {precision:.6f}, exact-span recall: {recall:.6f}, exact-span F1: {f1:.6f}")
            print(f"BIO-macro precision: {bio_precision:.6f}, BIO-macro recall: {bio_recall:.6f}, BIO-macro F1: {bio_f1:.6f}")

            if save_best and f1 >= self.test_best:
                self.test_best = f1
                self.save()
            self.model.train()
            return {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "metric_protocol": "exact_span_micro",
                "bio_precision": float(bio_precision),
                "bio_recall": float(bio_recall),
                "bio_f1": float(bio_f1),
                "bio_metric_protocol": "character_level_BIO_macro",
                "n_examples": sample_offset,
                "gold_spans": gold_span_count,
                "tokenizable_gold_spans": len(gold_spans),
                "dropped_gold_spans": self.eval_dropped_spans,
            }

    def load_best_model(self):
        gp_config_path = os.path.join(self.saved_model_dir, "gp_config.json")
        if not os.path.exists(gp_config_path):
            return
        with open(gp_config_path, "r", encoding="utf8") as f:
            gp_config = json.load(f)
        ner_config = AutoConfig.from_pretrained(self.saved_model_dir)
        encoder = AutoModel.from_config(config=ner_config)
        self.model = EffiGlobalPointer(encoder, gp_config["ent_type_size"], gp_config["inner_dim"])
        self.model.load_state_dict(torch.load(os.path.join(self.saved_model_dir, "pytorch_model.bin")))
        self.model = to_device(self.model, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.saved_model_dir)

    def save(self):
        print("saving model...")
        torch.save(self.model.state_dict(), os.path.join(self.saved_model_dir, "pytorch_model.bin"))
        self.tokenizer.save_pretrained(self.saved_model_dir)
        gp_config = {
            "model_name": self.model_name,
            "ent_type_size": hp.ent_cls_num,
            "inner_dim": 64,
        }
        with open(os.path.join(self.saved_model_dir, "gp_config.json"), "w", encoding="utf8") as fw:
            json.dump(gp_config, fw, ensure_ascii=False, indent=2)
        self.model.encoder.config.save_pretrained(self.saved_model_dir)


if __name__ == "__main__":
    trainer = Trainer()
    trainer.load_data()
    trainer.build_model()
    trainer.train()
    trainer.load_best_model()
    internal_metrics = trainer.test()
    if os.environ.get("SKIP_FINAL_EVAL", "false").lower() == "true":
        # NRC的运行器会在所有组件检查点冻结后，最后执行一次端到端的
        # 官方开发集评估。此跳过开关仅供该运行器使用；传统实验默认保留
        # 历史上的组件级官方评估。
        official_metrics = {
            "skipped": True,
            "reason": "deferred_to_final_pipeline_evaluation",
        }
    else:
        trainer.load_data(eval_path=os.environ["FINAL_EVAL_PATH"])
        official_metrics = trainer.test(save_best=False)
    metrics_path = os.environ["METRICS_PATH"]
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf8") as handle:
        json.dump({"internal_validation": internal_metrics, "official_development": official_metrics}, handle,
                  ensure_ascii=False, indent=2)
