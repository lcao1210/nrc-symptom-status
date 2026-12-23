import json
import os

import torch
import torch.utils.data as D
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from utils.tqdm_log import tqdm_log

from configs.model_config import get_model_path, ClassificationHparams as hp
from models.classification.data_loader import DataListTrain
from utils.device import get_device, to_device
from utils.seed import set_seed

LABEL2IDX = {"0": 0, "1": 1, "2": 2}
STATUS_LABELS = [0, 1, 2]


class Trainer:
    def __init__(self, model_name=None, model_id="", suffix="_context3"):
        set_seed()
        self.best = 0
        self.model_name = os.environ["MODEL_NAME"]
        self.model_id = model_id
        self.suffix = suffix
        self.pretrain_model_dir = get_model_path(self.model_name)
        self.saved_model_dir = os.environ["CHECKPOINT_DIR"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrain_model_dir)
        self.device = get_device()
        os.makedirs(self.saved_model_dir, exist_ok=True)

    def collate_fn(self, batch):
        data_lst = [data for data, _ in batch]
        data_lst = self.tokenizer(text=data_lst, return_tensors="pt", truncation=True, padding="max_length", max_length=hp.max_length)
        label_lst = [LABEL2IDX[label] for _, label in batch]
        label_lst = torch.tensor(label_lst).reshape((-1, 1))
        return data_lst, label_lst

    def load_data(self):
        train_path = os.environ["TRAIN_PATH"]
        with open(train_path, "r", encoding="utf8") as fr:
            train_data = json.load(fr)
        train_dataset = DataListTrain(data=train_data)
        self.train_loader = D.DataLoader(dataset=train_dataset, batch_size=hp.batch_size, shuffle=True, collate_fn=self.collate_fn)

        dev_path = os.environ["VAL_PATH"]
        with open(dev_path, "r", encoding="utf8") as fr:
            dev_data = json.load(fr)
        dev_dataset = DataListTrain(data=dev_data)
        eval_batch = int(getattr(hp, "eval_batch_size", 0) or hp.batch_size)
        self.dev_loader = D.DataLoader(dataset=dev_dataset, batch_size=eval_batch, collate_fn=self.collate_fn)

    def get_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        paras = dict(self.model.named_parameters())
        optimizer_grouped_parameters = [
            {"params": [p for n, p in paras.items() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
            {"params": [p for n, p in paras.items() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optimizer_grouped_parameters, lr=hp.lr)

    def build_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(self.pretrain_model_dir, num_labels=hp.num_labels)
        self.model = to_device(self.model, self.device)
        self.opt = self.get_optimizer()
        self.sche = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=hp.epochs)

    def train(self):
        accum = max(1, int(getattr(hp, "grad_accum_steps", 1)))
        self.model.train()
        for epoch in range(hp.epochs):
            print(f"Epoch {epoch + 1}")
            batch_iterator = tqdm_log(self.train_loader)
            self.opt.zero_grad()
            step = 0
            pending = False
            for batch_idx, input_data in enumerate(batch_iterator):
                data, label = to_device(input_data, self.device)
                output = self.model(**data, labels=label)
                self.loss = output.loss.mean() / accum
                self.loss.backward()
                pending = True
                if (batch_idx + 1) % accum:
                    continue
                self.opt.step()
                self.opt.zero_grad()
                pending = False
                step += 1

                if (step - 1) % hp.eval_step == 0:
                    batch_iterator.set_description("evaluating...")
                    self.test()
                    self.save()
                    self.model.train()

                lr = self.opt.param_groups[0]["lr"]
                batch_iterator.set_description(f"loss:{self.loss:.4f}, best:{self.best:.4f}, lr:{lr:.10f}")
            if pending:
                self.opt.step()
                self.opt.zero_grad()
            self.sche.step()

    def test(self):
        label_lst, output_lst = [], []
        self.model.eval()
        with torch.no_grad():
            for data, label in self.dev_loader:
                data = to_device(data, self.device)
                logits = self.model(**data).logits
                output = torch.argmax(logits, dim=1)
                label_lst += label.flatten().tolist()
                output_lst += output.tolist()
        self.f1 = f1_score(y_true=label_lst, y_pred=output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        self.precision = precision_score(y_true=label_lst, y_pred=output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        self.recall = recall_score(y_true=label_lst, y_pred=output_lst, labels=STATUS_LABELS, average="macro", zero_division=0)
        report = classification_report(y_true=label_lst, y_pred=output_lst, labels=STATUS_LABELS, zero_division=0)
        cm = confusion_matrix(y_true=label_lst, y_pred=output_lst, labels=STATUS_LABELS)
        print("classification report:")
        print(report)
        print(f"macro F1: {self.f1}")
        print(f"macro precision: {self.precision}")
        print(f"macro recall: {self.recall}")
        print("confusion matrix:")
        print(cm)

    def load_best_model(self):
        self.model = AutoModelForSequenceClassification.from_pretrained(self.saved_model_dir)
        self.model = to_device(self.model, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.saved_model_dir)

    def save(self):
        if self.best <= self.f1:
            print("saving model...")
            self.best = self.f1
            self.model.save_pretrained(self.saved_model_dir)
            self.tokenizer.save_pretrained(self.saved_model_dir)


if __name__ == "__main__":
    trainer = Trainer()
    trainer.load_data()
    trainer.build_model()
    trainer.train()
    trainer.load_best_model()
    trainer.test()
