"""
Step 2: Sentiment analysis lexicon + rating.
Menghasilkan: outputs/reviews_with_sentiment.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import CLEANED_REVIEWS, SENTIMENT_REVIEWS
from src.sentiment_analysis import analyze_dataframe


def main():
    print("=" * 70)
    print("STEP 2: SENTIMENT ANALYSIS")
    print("=" * 70)
    print(f"Loading cleaned reviews dari: {CLEANED_REVIEWS}")
    df = pd.read_csv(CLEANED_REVIEWS)
    print(f"Jumlah baris: {len(df):,}")

    df = analyze_dataframe(df, text_col="review_clean", rating_col="rating_num")

    dist = df["sentiment"].value_counts()
    print("\nDistribusi sentimen:")
    for label, count in dist.items():
        pct = count / len(df) * 100
        print(f"  {label:10s} : {count:5,} ({pct:5.1f}%)")

    df.to_csv(SENTIMENT_REVIEWS, index=False)
    print(f"\n[OK] Disimpan ke: {SENTIMENT_REVIEWS}")


if __name__ == "__main__":
    main()
