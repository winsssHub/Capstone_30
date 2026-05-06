"""
Sentiment Analysis untuk Ulasan Bahasa Indonesia.

Pendekatan: Hybrid Lexicon + Rating
-------------------------------------
1. Lexicon-based: hitung skor positif/negatif berdasarkan kata kunci.
2. Rating-based: skor dari rating (1-2 = neg, 3 = neutral, 4-5 = pos).
3. Final label = kombinasi keduanya untuk handle kasus rating tinggi tapi review jelek.
"""

from __future__ import annotations
from typing import Tuple, List
import pandas as pd

# =============================================================================
# Lexicon Bahasa Indonesia (kata sentimen positif & negatif untuk konteks kafe)
# =============================================================================
POSITIVE_WORDS = {
    # Kualitas umum
    "enak", "lezat", "nikmat", "mantap", "mantul", "mantab", "top", "bagus",
    "keren", "asik", "asyik", "sip", "ok", "okay", "best", "wow",
    "rekomendasi", "rekomen", "recommended", "recom", "favorite", "favorit",
    "puas", "memuaskan", "perfect", "sempurna", "luar biasa",
    # Suasana
    "nyaman", "cozy", "homy", "tenang", "asri", "sejuk", "adem", "rapi",
    "bersih", "estetik", "instagramable", "instagrammable", "aesthetic", "aesthethic",
    "indah", "cantik", "elegan", "klasik", "modern",
    # Pelayanan
    "ramah", "sopan", "cepat", "cekatan", "responsif", "helpful", "friendly",
    "profesional", "memuaskan", "baik",
    # Harga
    "murah", "terjangkau", "worth", "worthit", "worth-it", "affordable", "ekonomis",
    # Fasilitas
    "lengkap", "luas", "lega", "spacious",
    # Emosi
    "suka", "senang", "love", "cinta", "happy", "bahagia", "kangen",
    "balik", "kembali", "lagi",
}

NEGATIVE_WORDS = {
    # Kualitas umum
    "jelek", "buruk", "parah", "ancur", "hancur", "gagal", "kacau", "kecewa",
    "mengecewakan", "rugi", "boring", "membosankan", "biasa saja", "biasa aja",
    "standar", "medioker", "mediocre",
    # Suasana
    "kotor", "kumuh", "berisik", "ribut", "bising", "berantakan", "sumpek",
    "panas", "gerah", "pengap", "kotor", "bau", "sempit", "kecil", "padat",
    # Pelayanan
    "lama", "lambat", "lelet", "judes", "jutek", "ketus", "cuek", "kasar",
    "tidak ramah", "ga ramah", "gak ramah", "rude",
    # Harga
    "mahal", "kemahalan", "overpriced", "rugi", "menguras",
    # Makanan
    "hambar", "pahit kebanyakan", "amis", "asin", "keasinan", "hangus",
    "mentah", "tidak fresh", "basi", "lembek",
    # Fasilitas (negasi WiFi/stopkontak diatasi di feature_extraction)
    "minim", "kurang", "tidak ada", "tdk ada",
    # Emosi
    "benci", "nyebelin", "kapok", "tidak balik", "ga balik", "gak balik",
    "tidak rekomendasi", "ga rekomen", "skip",
}

# Kata negasi (membalik polaritas kata berikutnya)
NEGATION_WORDS = {"tidak", "bukan", "kurang", "ga", "gak", "tak", "ngga", "nggak", "engga"}


# =============================================================================
# Lexicon Scoring
# =============================================================================
def lexicon_score(text: str) -> Tuple[int, int]:
    """
    Hitung skor positif & negatif dari teks.

    Returns:
        (positive_count, negative_count)
    """
    if not isinstance(text, str) or not text:
        return 0, 0

    tokens = text.split()
    pos_count = 0
    neg_count = 0

    for i, token in enumerate(tokens):
        # Cek negasi sebelum kata (window 1-2 kata)
        is_negated = any(
            tokens[j] in NEGATION_WORDS
            for j in range(max(0, i - 2), i)
        )

        if token in POSITIVE_WORDS:
            if is_negated:
                neg_count += 1
            else:
                pos_count += 1
        elif token in NEGATIVE_WORDS:
            if is_negated:
                pos_count += 1
            else:
                neg_count += 1

    return pos_count, neg_count


def classify_sentiment(
    text: str,
    rating: float | None = None,
    rating_weight: float = 1.5,
) -> Tuple[str, float]:
    """
    Klasifikasi sentimen dengan kombinasi lexicon + rating.

    Args:
        text: teks ulasan (sudah dibersihkan)
        rating: rating numerik 1-5, atau None
        rating_weight: bobot rating relatif terhadap lexicon

    Returns:
        (label, score) dimana label in {positive, neutral, negative}
        dan score in [-1, 1]
    """
    pos_c, neg_c = lexicon_score(text)
    total = pos_c + neg_c

    # Lexicon score in [-1, 1]
    if total == 0:
        lex_score = 0.0
    else:
        lex_score = (pos_c - neg_c) / total

    # Rating score in [-1, 1]: rating 1 -> -1, rating 3 -> 0, rating 5 -> 1
    if rating is None or pd.isna(rating):
        rate_score = 0.0
        final = lex_score
    else:
        rate_score = (rating - 3.0) / 2.0  # 1->-1, 5->1
        # Weighted average
        final = (lex_score + rating_weight * rate_score) / (1 + rating_weight)

    # Label dari skor
    if final >= 0.2:
        label = "positive"
    elif final <= -0.2:
        label = "negative"
    else:
        label = "neutral"

    return label, round(final, 3)


def analyze_dataframe(
    df: pd.DataFrame,
    text_col: str = "review_clean",
    rating_col: str = "rating_num",
) -> pd.DataFrame:
    """
    Tambahkan kolom 'sentiment' dan 'sentiment_score' ke DataFrame.
    """
    df = df.copy()
    print("[Sentiment] Menjalankan klasifikasi sentimen...")

    labels: List[str] = []
    scores: List[float] = []

    for _, row in df.iterrows():
        text = row.get(text_col, "")
        rating = row.get(rating_col, None) if rating_col in df.columns else None
        label, score = classify_sentiment(text, rating)
        labels.append(label)
        scores.append(score)

    df["sentiment"] = labels
    df["sentiment_score"] = scores
    return df


if __name__ == "__main__":
    samples = [
        ("tempat cozy nyaman kopi enak ramah pelayan rekomen", 5),
        ("mahal banget pelayanan lama berisik kecewa", 1),
        ("lumayan biasa standar harga sesuai", 3),
        ("wifi cepat stopkontak banyak nyaman belajar", 5),
    ]
    for text, rate in samples:
        label, score = classify_sentiment(text, rate)
        print(f"[{label:8s} | score={score:+.2f}] {text!r}")
