import json
import os

import torch
import torch.utils.data as D
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from utils.tqdm_log import tqdm_log

from configs.datasets import get_dataset, mappings_path
from configs.model_config import get_model_path, NormRetrievalHparams as hp
from models.norm.retrieval.data_loader import DataListDev, DataListTrain
from utils.device import get_device, to_device
from utils.seed import set_seed


class Trainer:
    def __init__(self, model_name=None, model_id=""):
        set_seed()
        self.best = 0
        self.model_name = os.environ["MODEL_NAME"]
        self.recaller = os.environ["RECALLER"]
        self.model_id = model_id or (self.recaller if self.recaller != 'bge' else '')
        self.pretrain_model_dir = get_model_path(self.model_name)
        self.saved_model_dir = os.environ["CHECKPOINT_DIR"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrain_model_dir)
        self.device = get_device()
        os.makedirs(self.saved_model_dir, exist_ok=True)

        with open(mappings_path(get_dataset()), "r", encoding="utf-8") as fr:
            self.sym2id, _, _, _, _, _ = json.load(fr)

    def collate_fn_train(self, batch):
        text_lst, norm_lst, label_lst = [], [], []
        for data, label in batch:
            text_lst.append(data[0])
            norm_lst.append(data[1])
            label_lst.append(label)
        data_lst = self.tokenizer(
            text=text_lst, text_pair=norm_lst, return_tensors="pt", truncation=True, padding="max_length", max_length=hp.max_length
        )
        label_lst = torch.tensor(label_lst).reshape((-1, 1))
        return data_lst, label_lst

    def collate_fn_dev(self, batch):
        data, label = batch[0]
        text, norm_lst = data[0], data[1]
        if isinstance(norm_lst, str):
            norm_lst = [norm_lst]
        if not norm_lst:
            return None, label
        text_lst = [text] * len(norm_lst)
        data_lst = self.tokenizer(
            text=text_lst, text_pair=norm_lst, return_tensors="pt", truncation=True, padding="max_length", max_length=hp.max_length
        )
        return data_lst, label

    def load_data(self):
        train_path = os.environ["TRAIN_PATH"]
        with open(train_path, "r", encoding="utf8") as fr:
            self.train_data = json.load(fr)
        self.train_dataset = DataListTrain(data=self.train_data)
        self.train_loader = D.DataLoader(
            dataset=self.train_dataset, batch_size=hp.batch_size, shuffle=True, collate_fn=self.collate_fn_train
        )

        dev_path = os.environ["VAL_PATH"]
        with open(dev_path, "r", encoding="utf8") as fr:
            self.dev_data = json.load(fr)
        eval_limit = int(os.environ.get("EVAL_LIMIT", "0"))
        if eval_limit > 0:
            self.dev_data = self.dev_data[:eval_limit]
        self.dev_dataset = DataListDev(data=self.dev_data)
        self.dev_loader = D.DataLoader(dataset=self.dev_dataset, batch_size=1, collate_fn=self.collate_fn_dev)

        top1 = top2 = top3 = top5 = top10 = top20 = all_ = 0
        for data in self.dev_data:
            if not data["normalized_result"]:
                continue
            if data["normalized_result"][0] == data["label"]:
                top1 += 1
            if data["label"] in data["normalized_result"][:2]:
                top2 += 1
            if data["label"] in data["normalized_result"][:3]:
                top3 += 1
            if data["label"] in data["normalized_result"][:5]:
                top5 += 1
            if data["label"] in data["normalized_result"][:10]:
                top10 += 1
            if data["label"] in data["normalized_result"][:20]:
                top20 += 1
            if data["label"] in data["normalized_result"]:
                all_ += 1
        n = len(self.dev_data)
        print(f"Recall@1: {top1/n:.4f}, Recall@2: {top2/n:.4f}, Recall@3: {top3/n:.4f}, Recall@5: {top5/n:.4f}, Recall@10: {top10/n:.4f}, Recall@20: {top20/n:.4f}, all candidates: {all_/n:.4f}")

    def get_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        paras = dict(self.model.named_parameters())
        optimizer_grouped_parameters = [
            {"params": [p for n, p in paras.items() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in paras.items() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optimizer_grouped_parameters, lr=hp.lr)

    def build_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(self.pretrain_model_dir)
        self.model = to_device(self.model, self.device)
        self.opt = self.get_optimizer()
        self.sche = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=hp.epochs)

    def train(self):
        self.model.train()
        for epoch in range(hp.epochs):
            print(f"Epoch {epoch + 1}")
            batch_iterator = tqdm_log(self.train_loader)
            for batch_idx, input_data in enumerate(batch_iterator):
                data, label = to_device(input_data, self.device)
                output = self.model(**data, labels=label)
                self.loss = output.loss.mean()
                self.loss.backward()
                self.opt.step()
                self.opt.zero_grad()

                if batch_idx % hp.eval_step == 0:
                    batch_iterator.set_description("eval...")
                    self.test()
                    self.save()
                    self.model.train()

                lr = self.opt.param_groups[0]["lr"]
                batch_iterator.set_description(f"loss:{self.loss:.4f}, best:{self.best:.4f}, lr:{lr:.10f}")
            self.sche.step()

    def test(self):
        mrr, correct, total = 0, 0, 0
        self.model.eval()
        with torch.no_grad():
            for i, (data, label) in enumerate(self.dev_loader):
                total += 1
                if data is None:
                    continue
                data = to_device(data, self.device)
                logits = self.model(**data).logits

                if isinstance(self.dev_data[i]["normalized_result"], str):
                    pred_label = 1 if logits[0, 1] > logits[0, 0] else 0
                    if int(label) == pred_label:
                        correct += 1
                else:
                    pred = torch.sort(logits[:, 1], descending=True)
                    if label in self.dev_data[i]["normalized_result"]:
                        label_idx = self.dev_data[i]["normalized_result"].index(label)
                        pred_idx = pred.indices.tolist().index(label_idx)
                        mrr += 1 / (pred_idx + 1)
                        if pred_idx == 0:
                            correct += 1
        self.acc = correct / total if total else 0
        self.mrr = mrr / total if total else 0
        print(f"Accuracy: {self.acc:.4f}, MRR: {self.mrr:.4f}")

    def load_best_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(self.saved_model_dir)
        self.model = to_device(self.model, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.saved_model_dir)

    def save(self):
        metric = self.acc if isinstance(self.dev_data[0]["normalized_result"], str) else self.mrr
        if self.best <= metric:
            print("saving model...")
            self.best = metric
            self.model.save_pretrained(self.saved_model_dir)
            self.tokenizer.save_pretrained(self.saved_model_dir)


if __name__ == "__main__":
    trainer = Trainer()
    trainer.load_data()
    trainer.build_model()
    trainer.train()
    trainer.load_best_model()
    trainer.test()
