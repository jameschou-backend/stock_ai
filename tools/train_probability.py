import argparse
from datetime import datetime

from ml.probability import train_and_update_probabilities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    args = ap.parse_args()

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    n = train_and_update_probabilities(start=start, end=end)
    print(f"[OK] updated probabilities: {n} rows")


if __name__ == "__main__":
    main()
