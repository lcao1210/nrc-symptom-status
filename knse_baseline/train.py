"""KNSE对比实验训练入口。

环境变量约定与models/classification/train.py保持一致：
    MODEL_NAME编码器（bert/medbert/ehealth，经configs.get_model_path解析）
    TRAIN_PATH      KNSE三元组训练数据（prepare_knse.py生成）
    VAL_PATH        KNSE三元组内部验证数据（窗口级Macro-F1用于选点）
    CHECKPOINT_DIR最佳模型保存目录
    SEED随机种子（默认42，正式实验42,43,44,45,46）

KNSE专属环境变量见model.KnseHparams（batch/lr/epochs/prompt等），
默认值与论文4.1/4.3节一致：batch=64、lr=1e-5、epochs=20、soft prompt
a=10/b=5、窗口5轮（KNSE_MAX_TURNS）、每轮 ≤50 token（KNSE_MAX_UTTERANCE）、
知识最大长度64。

显存相关（由run_train.sh设置云端默认值，均可环境变量覆盖）：
    KNSE_BATCH_SIZE微批次大小（默认16，2080 Ti 11GB实测安全值）
    KNSE_GRAD_ACCUM梯度累积步数（默认4，16x4=论文有效batch 64）
    KNSE_AMP          1=混合精度训练（默认，约省一半激活显存）；0=全精度
"""

import json
import os
import sys

import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.model_config import get_model_path  # noqa: E402
from knse_baseline.data_loader import KnseCollator, KnseDataset, read_json  # noqa: E402
from knse_baseline.knowledge import load_knowledge_cache  # noqa: E402
from knse_baseline.model import STATUS_LABELS, KNSEModel, KnseHparams  # noqa: E402
from utils.device import get_device  # noqa: E402
from utils.seed import set_seed  # noqa: E402
from utils.tqdm_log import tqdm_log  # noqa: E402


class KnseTrainer:
    def __init__(self):
        self.hp = KnseHparams()
        set_seed()
        self.best = 0.0
        self.pretrain_model_dir = get_model_path(os.environ["MODEL_NAME"])
        self.saved_model_dir = os.environ["CHECKPOINT_DIR"]
        os.makedirs(self.saved_model_dir, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrain_model_dir)
        self.knowledge_cache = load_knowledge_cache(os.environ.get("KNOWLEDGE_CACHE", ""))
        self.device = get_device()

    def load_data(self):
        train_data = read_json(os.environ["TRAIN_PATH"])
        val_data = read_json(os.environ["VAL_PATH"])

        collator = KnseCollator(self.tokenizer, self.hp, is_training=True)
        self.train_loader = torch.utils.data.DataLoader(
            KnseDataset(train_data, self.tokenizer, self.knowledge_cache, self.hp),
            batch_size=self.hp.batch_size, shuffle=True, collate_fn=collator.collate,
        )
        self.val_loader = torch.utils.data.DataLoader(
            KnseDataset(val_data, self.tokenizer, self.knowledge_cache, self.hp),
            batch_size=self.hp.batch_size, shuffle=False, collate_fn=collator.collate,
        )
        print(f"KNSE 训练实例 {len(train_data)} 条，验证实例 {len(val_data)} 条，"
              f"知识缓存 {len(self.knowledge_cache)} 条，hypothesis 模式 {self.hp.hypothesis_mode}")

    def get_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        named = dict(self.model.named_parameters())
        grouped = [
            {"params": [p for n, p in named.items() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in named.items() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(grouped, lr=self.hp.lr)

    def build_model(self):
        self.model = KNSEModel(self.pretrain_model_dir, self.hp, sep_id=self.tokenizer.sep_token_id)
        self.model.to(self.device)
        self.opt = self.get_optimizer()
        self.sche = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=self.hp.epochs)
        # 显存优化：混合精度 + 梯度累积（有效batch = batch_size x grad_accum，保持论文64不变）
        self.amp = bool(getattr(self.device, "type", "cpu") == "cuda") and os.environ.get("KNSE_AMP", "1") == "1"
        self.grad_accum = int(os.environ.get("KNSE_GRAD_ACCUM", "1"))
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        if self.amp or self.grad_accum > 1:
            print(f"显存优化：AMP={self.amp}, 梯度累积={self.grad_accum}（有效 batch={self.hp.batch_size * self.grad_accum}）")

    def forward_batch(self, batch, token_spans):
        labels = batch.pop("labels", None)
        logits = self.model(**batch, token_spans=token_spans)
        return logits, labels

    def train(self):
        self.model.train()
        for epoch in range(self.hp.epochs):
            print(f"Epoch {epoch + 1}")
            iterator = tqdm_log(self.train_loader)
            self.opt.zero_grad()
            for batch_idx, batch in enumerate(iterator):
                token_spans = batch.pop("token_spans", None)
                batch = {key: value.to(self.device) for key, value in batch.items()}
                with torch.autocast(device_type="cuda", enabled=self.amp):
                    logits, labels = self.forward_batch(batch, token_spans)
                    loss = self.model.loss(logits, labels) / self.grad_accum
                self.scaler.scale(loss).backward()
                if (batch_idx + 1) % self.grad_accum == 0 or batch_idx == len(self.train_loader) - 1:
                    self.scaler.step(self.opt)
                    self.scaler.update()
                    self.opt.zero_grad()

                if batch_idx % self.hp.eval_step == 0:
                    iterator.set_description("evaluating...")
                    self.test()
                    self.save()
                    self.model.train()

                lr = self.opt.param_groups[0]["lr"]
                iterator.set_description(f"loss:{loss.item() * self.grad_accum:.4f}, best:{self.best:.4f}, lr:{lr:.10f}")
            self.sche.step()

    @torch.no_grad()
    def test(self):
        label_lst, output_lst = [], []
        self.model.eval()
        for batch in self.val_loader:
            token_spans = batch.pop("token_spans", None)
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", enabled=self.amp):
                logits, labels = self.forward_batch(batch, token_spans)
            output_lst += torch.argmax(logits, dim=1).tolist()
            label_lst += labels.tolist()
        self.f1 = f1_score(label_lst, output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        self.precision = precision_score(label_lst, output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        self.recall = recall_score(label_lst, output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        print(f"窗口级 macro F1: {self.f1:.4f}, precision: {self.precision:.4f}, recall: {self.recall:.4f}")
        return self.f1

    def save(self):
        if self.best <= self.f1:
            print("saving model...")
            self.best = self.f1
            torch.save(self.model.state_dict(), os.path.join(self.saved_model_dir, "pytorch_model.bin"))
            meta = {
                "model_name": os.environ["MODEL_NAME"],
                "pretrain_model_dir": self.pretrain_model_dir,
                "hypothesis_mode": self.hp.hypothesis_mode,
                "prompt_a": self.hp.prompt_a, "prompt_b": self.hp.prompt_b,
                "hard_template": self.hp.hard_template,
                "max_length": self.hp.max_length,
                "max_premise": self.hp.max_premise,
                "max_utterance": self.hp.max_utterance,
                "max_turns": self.hp.max_turns,
                "max_hypothesis": self.hp.max_hypothesis,
                "max_knowledge": self.hp.max_knowledge,
                "window_macro_f1": self.f1,
                "seed": int(os.environ.get("SEED", "42")),
                "knowledge_cache": os.environ.get("KNOWLEDGE_CACHE", ""),
            }
            with open(os.path.join(self.saved_model_dir, "knse_config.json"), "w", encoding="utf-8") as fw:
                json.dump(meta, fw, ensure_ascii=False, indent=2)

    def load_best_model(self):
        state = torch.load(os.path.join(self.saved_model_dir, "pytorch_model.bin"), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)


if __name__ == "__main__":
    trainer = KnseTrainer()
    trainer.load_data()
    trainer.build_model()
    trainer.train()
    trainer.load_best_model()
    trainer.test()
