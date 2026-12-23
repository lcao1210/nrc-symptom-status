"""KNSE模型复现（Chen et al., "KNSE: A Knowledge-aware Natural Language
Inference Framework for Dialogue Symptom Status Recognition", Findings of ACL 2023）。

按论文3.3节实现：
  1. Encoder：将(premise, hypothesis, knowledge)以[SEP]拼接后输入BERT，
     得到H_P、H_H、H_K三段隐向量。
  2. Utterance Aggregation：以hypothesis（或knowledge）为查询，对premise
     每个utterance内的token做双线性打分 + 段内softmax，聚合为
     utterance级向量：a[i][j] = max_k(H_P[i][j] W H_H[k]^T)，p = softmax，
     C[i] = sum_j p[j] H_P[i][j]。
  3. Self-Attention：SA(C, C, C)（注意力 + 残差 + LayerNorm）。
  4. Cross-Attention：CA(C_sa, H_H, H_H)（注意力 + 残差 + LayerNorm）。
  5. BiGRU：对每轮拼接特征[C_hyp_ca; C_knw_ca]递归更新，取双向最终状态
     拼接后经线性层输出三分类（absent / present / unknown）。

Hypothesis两种生成方式（论文3.3.1）：
  soft：a个可训练prompt token + 症状token + b个可训练prompt token
        （默认a=10, b=5），prompt嵌入可训练；
  hard：固定模板（论文为 "The patient has a {}."，此处使用其中文等价模板）。

与论文实验的对应关系：
  - 编码器为BERT-base；本仓库默认换成共享前端的中文医疗编码器
    （bert/medbert/ehealth），保证对比在同一表征预算下进行。
  - 对话窗口（论文4.1节）：滑动窗口5轮utterance（prepare_knse.py构建）；
    每轮截断至50 token，保证premise不超过BERT限制256（论文4.3节），
    见data_loader.KnseCollator的max_utterance / max_turns。
  - 症状实体识别与标准化不在KNSE内（论文3.2节明确SER非其研究重点），
    端到端推理时复用主实验的NER + 标准化checkpoint，见inference.py。
  - 知识缺失（缓存无对应症状）等价于论文w/o knowledge消融。
"""

import os
import sys

import torch
import torch.nn as nn
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STATUS_LABELS = [0, 1, 2]  # 0=absent, 1=present, 2=unknown（对应NLI的contradiction/entailment/neutral）


class KnseHparams:
    """训练超参数；论文4.3节设置 + 环境变量覆盖。"""

    batch_size = int(os.environ.get("KNSE_BATCH_SIZE", "64"))
    lr = float(os.environ.get("KNSE_LR", "1e-5"))
    epochs = int(os.environ.get("KNSE_EPOCHS", "20"))
    num_labels = 3
    max_length = int(os.environ.get("KNSE_MAX_LENGTH", "384"))
    max_premise = int(os.environ.get("KNSE_MAX_PREMISE", "268"))
    max_utterance = int(os.environ.get("KNSE_MAX_UTTERANCE", "50"))  # 论文4.3：每轮 ≤50 token
    max_turns = int(os.environ.get("KNSE_MAX_TURNS", "5"))  # 论文4.1：窗口5轮
    max_hypothesis = int(os.environ.get("KNSE_MAX_HYPOTHESIS", "48"))
    max_knowledge = int(os.environ.get("KNSE_MAX_KNOWLEDGE", "64"))
    hypothesis_mode = os.environ.get("KNSE_HYPOTHESIS_MODE", "soft")  # soft / hard
    prompt_a = int(os.environ.get("KNSE_PROMPT_A", "10"))
    prompt_b = int(os.environ.get("KNSE_PROMPT_B", "5"))
    hard_template = os.environ.get("KNSE_HARD_TEMPLATE", "病人有{term}症状。")
    attn_heads = int(os.environ.get("KNSE_ATTN_HEADS", "8"))
    dropout = float(os.environ.get("KNSE_DROPOUT", "0.1"))
    gru_hidden = int(os.environ.get("KNSE_GRU_HIDDEN", "256"))
    eval_step = int(os.environ.get("KNSE_EVAL_STEP", "300"))


def _attention_block(hidden_size, heads, dropout):
    """MultiheadAttention + 残差 + LayerNorm（论文SA/CA模块定义）。"""
    return nn.ModuleDict({
        "attn": nn.MultiheadAttention(hidden_size, heads, dropout=dropout, batch_first=True),
        "norm": nn.LayerNorm(hidden_size),
    })


def _run_attention(block, query, key, value, key_padding_mask=None):
    output, _ = block["attn"](query, key, value, key_padding_mask=key_padding_mask, need_weights=False)
    return block["norm"](query + output)


class KNSEModel(nn.Module):
    def __init__(self, encoder_path, hparams: KnseHparams = None, sep_id=None):
        super().__init__()
        hp = hparams or KnseHparams()
        self.hp = hp
        self.bert = AutoModel.from_pretrained(encoder_path)
        # 序列分隔符id：优先使用调用方tokenizer的sep id，避免与
        # config.sep_token_id缺省值不一致导致分段失败
        self.sep_id = sep_id if sep_id is not None else (self.bert.config.sep_token_id or 102)
        hidden = self.bert.config.hidden_size

        if hp.hypothesis_mode not in {"soft", "hard"}:
            raise ValueError(f"未知 hypothesis 模式：{hp.hypothesis_mode}")
        if hp.hypothesis_mode == "soft":
            self.prompt_embedding = nn.Embedding(hp.prompt_a + hp.prompt_b, hidden)
            nn.init.normal_(self.prompt_embedding.weight, std=0.02)

        # 双线性打分矩阵W（utterance aggregation，公式1）
        self.W_hyp = nn.Parameter(torch.empty(hidden, hidden))
        self.W_knw = nn.Parameter(torch.empty(hidden, hidden))
        for param in (self.W_hyp, self.W_knw):
            nn.init.xavier_uniform_(param)

        # hypothesis分支与knowledge分支各配一组SA / CA
        self.self_attn_hyp = _attention_block(hidden, hp.attn_heads, hp.dropout)
        self.cross_attn_hyp = _attention_block(hidden, hp.attn_heads, hp.dropout)
        self.self_attn_knw = _attention_block(hidden, hp.attn_heads, hp.dropout)
        self.cross_attn_knw = _attention_block(hidden, hp.attn_heads, hp.dropout)

        self.gru = nn.GRU(2 * hidden, hp.gru_hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(2 * hp.gru_hidden, hp.num_labels)
        self.dropout = nn.Dropout(hp.dropout)
        self.criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    # 输入构造辅助
    # ------------------------------------------------------------------
    def build_hypothesis_text(self, term):
        """返回用于collate的hypothesis文本（soft模式只填症状本身）。"""
        term = str(term)
        if self.hp.hypothesis_mode == "hard":
            return self.hp.hard_template.format(term=term)
        return term

    def _replace_prompt_embeddings(self, input_ids, prompt_positions):
        """soft prompt：把prompt位置的词嵌入替换为可训练嵌入（P-tuning式）。"""
        embeds = self.bert.embeddings.word_embeddings(input_ids)
        if prompt_positions is None:
            return embeds
        for sample_index, positions in enumerate(prompt_positions.tolist()):
            valid_positions = [position for position in positions if position >= 0]
            if valid_positions:
                count = len(valid_positions)
                # 第i个prompt槽位对应embedding的第i行
                embeds[sample_index, valid_positions] = self.prompt_embedding.weight[:count]
        return embeds

    @staticmethod
    def _token_spans(input_ids, sep_id, attention_mask, token_type_ids=None):
        """无显式spans时的后备恢复（正常路径由KnseCollator显式给出）。

        布局[CLS] premise(含轮次间[SEP]) [SEP] hyp [SEP] knw [SEP]：
        优先用token_type_ids定位hypothesis段（=1），premise内部的
        [SEP]即utterance边界。
        """
        sample_spans = []
        for sample_index, (ids, mask) in enumerate(zip(input_ids.tolist(), attention_mask.tolist())):
            length = int(sum(mask))
            sep_positions = [index for index, token in enumerate(ids[:length]) if token == sep_id]
            hyp_start = None
            if token_type_ids is not None:
                tti = token_type_ids[sample_index].tolist()
                hyp_start = next((index for index in range(1, length) if tti[index] == 1), None)
            if hyp_start is not None and hyp_start > 1:
                premise_end = hyp_start - 1  # premise末尾的[SEP]
                knowledge_start = next(
                    (index + 1 for index in range(length - 1, hyp_start, -1) if ids[index] == sep_id),
                    length,
                )
            else:  # 退化：无token_type_ids信息时按前两个[SEP]切分
                first_sep = sep_positions[0] if sep_positions else max(length - 1, 1)
                second_sep = sep_positions[1] if len(sep_positions) > 1 else first_sep
                premise_end = first_sep
                hyp_start = first_sep + 1
                knowledge_start = second_sep + 1
            premise_ids = ids[1:premise_end]
            boundaries = [0] + [index - 1 for index in range(1, premise_end) if ids[index] == sep_id] + [len(premise_ids)]
            utterance_ranges = [
                (start, end) for start, end in zip(boundaries[:-1], boundaries[1:]) if end > start
            ] or [(0, len(premise_ids))]
            sample_spans.append({
                "premise": (1, premise_end),
                "hyp": (hyp_start, knowledge_start - 1 if knowledge_start > hyp_start else length),
                "knw": (knowledge_start, length),
                "utterance_ranges": utterance_ranges,
            })
        return sample_spans

    @staticmethod
    def _aggregate_utterances(premise_hidden, utterance_ranges, query_hidden, bilinear_matrix):
        """公式1：utterance aggregation。query_hidden为H_H或H_K。"""
        if premise_hidden.shape[0] == 0 or query_hidden.shape[0] == 0:
            return torch.zeros(0, premise_hidden.shape[-1], device=premise_hidden.device)
        scores = premise_hidden @ bilinear_matrix @ query_hidden.T  # (Lp, Lh)
        scores = scores.max(dim=1).values  # a[j] = max_k(...)
        aggregated = []
        for start, end in utterance_ranges:
            segment = scores[start:end]
            if segment.numel() == 0:
                aggregated.append(torch.zeros(premise_hidden.shape[-1], device=premise_hidden.device))
                continue
            weights = torch.softmax(segment, dim=0)
            aggregated.append(weights @ premise_hidden[start:end])
        return torch.stack(aggregated, dim=0)  # (n_utt, d)

    def _matching_features(self, premise_hidden, utterance_ranges, cond_hidden, self_block, cross_block, bilinear_matrix):
        """对一路条件文本（hypothesis或knowledge）计算C_sa与C_ca。"""
        device = premise_hidden.device
        empty = torch.zeros(1, premise_hidden.shape[-1], device=device)
        if premise_hidden.shape[0] == 0:
            return empty
        c_hyp = self._aggregate_utterances(premise_hidden, utterance_ranges, cond_hidden, bilinear_matrix)
        if c_hyp.shape[0] == 0:
            return empty
        c_sa = _run_attention(self_block, c_hyp, c_hyp, c_hyp)  # 公式2
        if cond_hidden.shape[0] == 0:
            return c_sa
        c_ca = _run_attention(cross_block, c_sa, cond_hidden, cond_hidden)  # 公式3
        return c_ca

    # ------------------------------------------------------------------
    # 前向
    # ------------------------------------------------------------------
    def forward(self, input_ids, token_type_ids, attention_mask,
                prompt_positions=None, token_spans=None):
        if self.hp.hypothesis_mode == "soft":
            embeds = self._replace_prompt_embeddings(input_ids, prompt_positions)
            hidden = self.bert(inputs_embeds=embeds, attention_mask=attention_mask,
                               token_type_ids=token_type_ids).last_hidden_state
        else:
            hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                               token_type_ids=token_type_ids).last_hidden_state

        if token_spans is None:
            token_spans = self._token_spans(input_ids, self.sep_id, attention_mask, token_type_ids)

        logits = []
        for sample_index, spans in enumerate(token_spans):
            sample_hidden = hidden[sample_index]
            premise_hidden = sample_hidden[spans["premise"][0]:spans["premise"][1]]
            hyp_hidden = sample_hidden[spans["hyp"][0]:spans["hyp"][1]]
            knw_hidden = sample_hidden[spans["knw"][0]:spans["knw"][1]]

            c_hyp_ca = self._matching_features(
                premise_hidden, spans["utterance_ranges"], hyp_hidden,
                self.self_attn_hyp, self.cross_attn_hyp, self.W_hyp,
            )
            c_knw_ca = self._matching_features(
                premise_hidden, spans["utterance_ranges"], knw_hidden,
                self.self_attn_knw, self.cross_attn_knw, self.W_knw,
            )
            features = self._align_features(c_hyp_ca, c_knw_ca)  # (n_utt, 2d)，公式4的输入序列

            outputs, _ = self.gru(features.unsqueeze(0))  # (1, n_utt, 2*gru_hidden)
            sequence = outputs[0]
            # 双向最终状态：前向取最后一个有效时刻，后向取第一个时刻
            final = torch.cat([sequence[-1, : self.hp.gru_hidden], sequence[0, self.hp.gru_hidden:]], dim=-1)
            logits.append(self.classifier(self.dropout(final)))

        return torch.stack(logits, dim=0)

    @staticmethod
    def _align_features(c_hyp, c_knw):
        """将两路匹配特征按时间维补零对齐后拼接（正常情况下二者长度相等）。"""
        steps = max(c_hyp.shape[0], c_knw.shape[0], 1)

        def pad_to_steps(value):
            if value.shape[0] == steps:
                return value
            padding = torch.zeros(steps - value.shape[0], value.shape[-1], device=value.device)
            return torch.cat([value, padding], dim=0)

        return torch.cat([pad_to_steps(c_hyp), pad_to_steps(c_knw)], dim=-1)

    def loss(self, logits, labels):
        return self.criterion(logits, labels)

    @torch.no_grad()
    def predict_probs(self, **inputs):
        logits = self.forward(**inputs)
        return torch.softmax(logits, dim=-1)
