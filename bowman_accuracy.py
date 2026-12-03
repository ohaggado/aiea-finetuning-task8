import argparse
import json

import pandas as pd


def load_preds(path):
    return pd.read_csv(path)


def bowman_accuracy(preds, rows=None):
    """Accuracy over rows with a gold label (gt != 'UNK'), optionally on a subset of row indices."""
    df = preds if rows is None else preds.iloc[list(rows)]
    df = df[df["gt"] != "UNK"]
    return float((df["gt"] == df["pred"]).mean()), len(df)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", default="6_snli_1.0_dev.csv")
    args = parser.parse_args()

    preds = load_preds(args.preds)
    acc, n = bowman_accuracy(preds)
    print(f"Bowman/LSTM (6.pth) accuracy on SNLI dev: {acc:.4f}  ({n} labeled examples, "
          f"{(preds['gt'] == 'UNK').sum()} without a gold label skipped)")

    with open("bowman_accuracy.json", "w", encoding="utf-8") as f:
        json.dump({"model": "bowman_snli/6.pth", "split": "snli_1.0_dev",
                   "accuracy": acc, "n": n}, f, indent=2)
    print("Saved bowman_accuracy.json")


if __name__ == "__main__":
    main()
