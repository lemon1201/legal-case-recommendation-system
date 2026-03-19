import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
from lcrs.training.bert_label_extractor import train_label_extractor

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/processed/case_corpus.csv")
    parser.add_argument("--out", default="artifacts/bert_label_extractor")
    parser.add_argument("--model", default="bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train_label_extractor(args.train, args.out, args.model, args.epochs, args.batch_size, args.lr)
    print(f"label extractor saved: {args.out}")
