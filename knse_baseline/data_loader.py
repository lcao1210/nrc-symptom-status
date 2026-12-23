"""KNSE训练/评测数据集与批处理构造。

序列布局（与论文4.3节一致，总长不超过编码器限制；三段边界由本模块
显式计算并通过token_spans传给模型，不再从序列中猜测）：
    [CLS] u1 [SEP] u2 [SEP] ... u5 [SEP] hypothesis [SEP] knowledge [SEP] [PAD...]

窗口与长度（论文4.1/4.3节）：
    max_turns窗口5轮utterance（超出时保留中间窗口）
    max_utterance每轮截断至50 token
    由此premise ≤ 5x50+4 ≈ 254（<256）；hyp/knowledge预算见KnseHparams。

soft prompt时，hypothesis两侧的可训练prompt token以[PAD] id占位，
由模型在前向中替换为可训练嵌入；其绝对位置随premise长度变化，因此
collate显式返回prompt_positions。
"""

import json

import torch

from knse_baseline.model import KnseHparams


def read_json(path):
    with open(path, "r", encoding="utf8") as fr:
        return json.load(fr)


def split_turns(premise_or_utterances):
    """兼容两种输入：utterances列表，或以[SEP]连接的premise文本。"""
    if isinstance(premise_or_utterances, (list, tuple)):
        return [str(turn).strip() for turn in premise_or_utterances if str(turn).strip()]
    return [part.strip() for part in str(premise_or_utterances).split("[SEP]") if part.strip()]


class KnseDataset(torch.utils.data.Dataset):
    """每条实例：{"utterances"|"premise", "symptom", "norm", "label"}；knowledge由缓存按norm注入。"""

    def __init__(self, data, tokenizer, knowledge_cache=None, hp: KnseHparams = None):
        self.turns = [split_turns(item.get("utterances") or item.get("premise", "")) for item in data]
        self.terms = [str(item.get("norm") or item.get("symptom") or "") for item in data]
        self.labels = [int(item["label"]) for item in data]
        self.tokenizer = tokenizer
        self.knowledge_cache = knowledge_cache or {}
        self.hp = hp or KnseHparams()

    def __len__(self):
        return len(self.terms)

    def knowledge_of(self, index):
        term = self.terms[index]
        return str(self.knowledge_cache.get(term, "")).strip() if term else ""

    def __getitem__(self, index):
        return self.turns[index], self.terms[index], self.knowledge_of(index), self.labels[index]


class KnseCollator:
    def __init__(self, tokenizer, hp: KnseHparams = None, is_training=True):
        self.tokenizer = tokenizer
        self.hp = hp or KnseHparams()
        self.cls_id = tokenizer.cls_token_id
        self.sep_id = tokenizer.sep_token_id
        self.pad_id = tokenizer.pad_token_id
        self.is_training = is_training

    def encode_premise(self, turns):
        """逐轮编码并截断（论文：每轮 ≤50 token），返回premise_ids与utterance_ranges。"""
        hp = self.hp
        if len(turns) > hp.max_turns:  # 超窗时保留中间窗口（目标轮居中）
            extra = len(turns) - hp.max_turns
            turns = turns[extra // 2: extra // 2 + hp.max_turns]
        premise_ids, utterance_ranges = [], []
        for k, turn in enumerate(turns):
            start = len(premise_ids)
            premise_ids.extend(self.tokenizer.encode(turn, add_special_tokens=False)[: hp.max_utterance])
            utterance_ranges.append((start, len(premise_ids)))
            if k < len(turns) - 1:
                premise_ids.append(self.sep_id)
        if len(premise_ids) > hp.max_premise:  # 安全上限（正常不会触发）
            premise_ids = premise_ids[: hp.max_premise]
            utterance_ranges = [(s, min(e, hp.max_premise)) for s, e in utterance_ranges]
            utterance_ranges = [(s, e) for s, e in utterance_ranges if e > s] or [(0, len(premise_ids))]
        return premise_ids, utterance_ranges

    def encode_one(self, turns, term, knowledge):
        hp = self.hp
        premise_ids, utterance_ranges = self.encode_premise(turns)
        if hp.hypothesis_mode == "hard":
            hypothesis_ids = self.tokenizer.encode(hp.hard_template.format(term=term),
                                                   add_special_tokens=False)[: hp.max_hypothesis]
            prompt_positions = [-1] * (hp.prompt_a + hp.prompt_b)
        else:
            # soft prompt：在症状token前后插入占位token（pad id），
            # 前向时由模型替换为可训练嵌入；占位id不参与词义
            term_ids = self.tokenizer.encode(term, add_special_tokens=False)
            budget = max(1, hp.max_hypothesis - hp.prompt_a - hp.prompt_b)
            term_ids = term_ids[:budget]
            hypothesis_ids = [self.pad_id] * hp.prompt_a + term_ids + [self.pad_id] * hp.prompt_b
            hyp_start = len(premise_ids) + 2  # [CLS] P [SEP]之后
            prompt_positions = list(range(hyp_start, hyp_start + hp.prompt_a))
            prompt_positions += list(range(hyp_start + hp.prompt_a + len(term_ids), hyp_start + len(hypothesis_ids)))
        knowledge_ids = self.tokenizer.encode(knowledge, add_special_tokens=False)[: hp.max_knowledge]

        # [CLS] P [SEP] H [SEP] K [SEP]
        input_ids = (
            [self.cls_id] + premise_ids + [self.sep_id]
            + hypothesis_ids + [self.sep_id]
            + knowledge_ids + [self.sep_id]
        )
        token_type_ids = (
            [0] * (len(premise_ids) + 2) + [1] * (len(hypothesis_ids) + 1) + [0] * (len(knowledge_ids) + 1)
        )

        attention_mask = [1] * len(input_ids)
        while len(input_ids) < hp.max_length:
            input_ids.append(self.pad_id)
            token_type_ids.append(0)
            attention_mask.append(0)
        while len(prompt_positions) < hp.prompt_a + hp.prompt_b:
            prompt_positions.append(-1)

        # 显式三段边界（相对整个序列，左闭右开）——不再依赖从序列中恢复
        premise_start = 1
        premise_end = 1 + len(premise_ids)
        hyp_start = premise_end + 1
        knw_start = hyp_start + len(hypothesis_ids) + 1
        token_spans = {
            "premise": (premise_start, premise_end),
            "hyp": (hyp_start, hyp_start + len(hypothesis_ids)),
            "knw": (knw_start, knw_start + len(knowledge_ids)),
            "utterance_ranges": utterance_ranges,
        }

        return {
            "input_ids": input_ids[: hp.max_length],
            "token_type_ids": token_type_ids[: hp.max_length],
            "attention_mask": attention_mask[: hp.max_length],
            "prompt_positions": prompt_positions,
            "token_spans": token_spans,
        }

    def collate(self, batch):
        encoded = [self.encode_one(turns, term, knowledge) for turns, term, knowledge, _ in batch]
        labels = [label for _, _, _, label in batch]
        result = {
            "input_ids": torch.tensor([item["input_ids"] for item in encoded], dtype=torch.long),
            "token_type_ids": torch.tensor([item["token_type_ids"] for item in encoded], dtype=torch.long),
            "attention_mask": torch.tensor([item["attention_mask"] for item in encoded], dtype=torch.long),
        }
        if self.hp.hypothesis_mode == "soft":
            result["prompt_positions"] = torch.tensor([item["prompt_positions"] for item in encoded], dtype=torch.long)
        result["token_spans"] = [item["token_spans"] for item in encoded]
        if self.is_training:
            result["labels"] = torch.tensor(labels, dtype=torch.long)
        return result
