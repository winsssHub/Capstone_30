"""
Step 2: Sentiment Analysis menggunakan IndoBERT.
Menghasilkan: outputs/reviews_with_sentiment.csv

Catatan:
- IndoBERT bekerja optimal dengan teks ASLI (atau lightly cleaned),
  bukan teks yang sudah di-stopword/stem.
- Script ini mengirim kolom 'review' (asli) ke IndoBERT.
  Jika tidak tersedia, fallback ke 'review_clean'.
- Kolom 'review_clean' dan 'rating_num' dari step 1 tetap dipertahankan
  di output agar step selanjutnya (feature extraction) tidak terpengaruh.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import CLEANED_REVIEWS, SENTIMENT_REVIEWS
from src.sentiment_analysis import analyze_dataframe


def main():
    print("=" * 70)
    print("STEP 2: SENTIMENT ANALYSIS - IndoBERT")
    print("=" * 70)

    print(f"Loading cleaned reviews dari: {CLEANED_REVIEWS}")
    df = pd.read_csv(CLEANED_REVIEWS)
    print(f"Jumlah baris: {len(df):,}")
    print("Kolom tersedia:", list(df.columns))

    # ------------------------------------------------------------------
    # Pilih kolom teks yang dikirim ke IndoBERT.
    # IndoBERT bekerja lebih baik dengan teks asli (sebelum stopword-removal),
    # jadi kita prioritaskan kolom 'review' (teks mentah).
    # Jika tidak ada 'review', fallback ke 'review_clean'.
    # ------------------------------------------------------------------
    if "review" in df.columns:
        text_col = "review"
        print(f"\n[INFO] Menggunakan kolom '{text_col}' (teks asli) untuk IndoBERT.")
    else:
        text_col = "review_clean"
        print(f"\n[INFO] Kolom 'review' tidak ditemukan, fallback ke '{text_col}'.")

    # ------------------------------------------------------------------
    # Jalankan IndoBERT sentiment analysis
    # ------------------------------------------------------------------
    df = analyze_dataframe(df, text_col=text_col, rating_col="rating_num")

    # ------------------------------------------------------------------
    # Tampilkan distribusi
    # ------------------------------------------------------------------
    dist = df["sentiment"].value_counts()
    print("\nDistribusi sentimen final:")
    for label, count in dist.items():
        pct = count / len(df) * 100
        bar = "X" * int(pct / 2)
        print(f"  {label:10s} : {count:5,} ({pct:5.1f}%) {bar}")

    # ------------------------------------------------------------------
    # Simpan output
    # ------------------------------------------------------------------
    df.to_csv(SENTIMENT_REVIEWS, index=False)
    print(f"\n[OK] Disimpan ke: {SENTIMENT_REVIEWS}")
    print("Kolom output:", list(df.columns))


if __name__ == "__main__":
    main()
