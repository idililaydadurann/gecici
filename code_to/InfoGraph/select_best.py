import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", default="best_validation_model.tsv")
    args = parser.parse_args()

    df = pd.read_csv(args.results, sep="\t")
    df = df[df["epoch"] > 0]

    best = df.sort_values(
        ["top1", "mrr", "cosine_gap"],
        ascending=False
    ).head(1)

    best.to_csv(args.output, sep="\t", index=False)
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()

