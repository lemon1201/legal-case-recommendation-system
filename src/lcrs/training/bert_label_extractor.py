from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from lcrs.training.margin_softmax import MarginSoftmaxLoss


class LabelDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.texts, self.labels, self.tok, self.max_length = texts, labels, tokenizer, max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(self.texts[idx], truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def train_label_extractor(train_csv: str, out_dir: str, model_name: str = "bert-base-chinese", epochs: int = 2, batch_size: int = 8, lr: float = 2e-5) -> None:
    df = pd.read_csv(train_csv)
    labels = sorted(df["label_id"].unique().tolist())
    label2id = {v: i for i, v in enumerate(labels)}
    y = df["label_id"].map(label2id).astype(int).tolist()
    texts = (df["title"].fillna("") + " " + df["content"].fillna("")) .tolist()

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))
    ds = LabelDataset(texts, y, tok)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = MarginSoftmaxLoss(margin=0.35, scale=30.0)

    model.train()
    for _ in range(epochs):
        for batch in dl:
            labels_tensor = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            loss = criterion(logits, labels_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    pd.Series(labels).to_csv(out / "labels.csv", index=False)
