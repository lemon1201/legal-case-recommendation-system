import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

import argparse
from lcrs.data_processing.etl import build_case_corpus

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/seed/cases_raw.csv")
    parser.add_argument("--out", default="data/processed/case_corpus.csv")
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    build_case_corpus(args.raw, args.out)
    print(f"corpus built: {args.out}")
