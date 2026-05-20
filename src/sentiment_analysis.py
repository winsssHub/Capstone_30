"""
Sentiment Analysis untuk Ulasan Bahasa Indonesia.

Pendekatan: IndoBERT (Machine Learning)
-----------------------------------------
Menggunakan model IndoBERT yang sudah di-fine-tune untuk sentiment analysis
pada teks Bahasa Indonesia. Model diambil dari HuggingFace:

    ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa

Model ini mengeluarkan label:
    - positif  -> dipetakan ke "positive"
    - netral   -> dipetakan ke "neutral"
    - negatif  -> dipetakan ke "negative"

Catatan penggunaan:
- Model dimuat secara lazy (saat pertama kali dibutuhkan) untuk efisiensi.
- Inferensi dilakukan secara batch untuk performa optimal.
- Teks yang dikirim sebaiknya BELUM di-stopword/stem agar BERT dapat
  menangkap konteks kalimat dengan baik.
"""

from __future__ import annotations

import re
import warnings
from typing import List, Optional, Tuple

import pandas as pd

# Sembunyikan pesan warning yang tidak kritis dari transformers
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")

# =============================================================================
# Konfigurasi Model
# =============================================================================
MODEL_NAME = "ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa"

# Maksimum panjang token yang dikirim ke model (IndoBERT: maks 512)
MAX_LENGTH = 128

# Ukuran batch untuk inferensi (turunkan jika OOM di GPU/CPU RAM terbatas)
BATCH_SIZE = 32

# Pemetaan label model -> label sistem
LABEL_MAP = {
    "positif": "positive",
    "netral":  "neutral",
    "negatif": "negative",
    # Cadangan jika model menggunakan label numerik (LABEL_0, LABEL_1, dst.)
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
    "positive": "positive",
    "neutral":  "neutral",
    "negative": "negative",
}

# =============================================================================
# Lazy Model Loader
# =============================================================================
_pipeline = None  # Cache global pipeline


def _get_pipeline():
    """
    Muat model IndoBERT secara lazy (hanya dimuat sekali).

    Menggunakan HuggingFace `pipeline` agar portabel di CPU maupun GPU.
    """
    global _pipeline

    if _pipeline is not None:
        return _pipeline

    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise ImportError(
            "Library 'transformers' belum terpasang.\n"
            "Jalankan: pip install transformers torch sentencepiece"
        ) from exc

    import importlib

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "Library 'torch' belum terpasang.\n"
            "Jalankan: pip install torch"
        ) from exc

    device = 0 if torch.cuda.is_available() else -1  # 0 = GPU, -1 = CPU
    device_name = "GPU (CUDA)" if device == 0 else "CPU"
    print(f"[IndoBERT] Memuat model dari: {MODEL_NAME}")
    print(f"[IndoBERT] Device: {device_name}")

    _pipeline = hf_pipeline(
        task="text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
        truncation=True,
        max_length=MAX_LENGTH,
        batch_size=BATCH_SIZE,
    )

    print("[IndoBERT] Model berhasil dimuat.")
    return _pipeline


# =============================================================================
# Preprocessing Ringan (khusus sebelum kirim ke BERT)
# =============================================================================
def _light_clean(text: str) -> str:
    """
    Bersihkan teks secara minimal sebelum dikirim ke IndoBERT.

    BERT sudah menangani konteks dengan baik, jadi kita TIDAK hapus
    stopwords atau melakukan stemming. Hanya bersihkan noise teknis.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Hapus URL
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Hapus mention & hashtag
    text = re.sub(r"[@#]\w+", "", text)
    # Hapus karakter non-alfanumerik kecuali spasi dan tanda baca umum
    text = re.sub(r"[^\w\s.,!?]", " ", text)
    # Normalisasi whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =============================================================================
# Fungsi Klasifikasi Tunggal
# =============================================================================
def classify_sentiment(
    text: str,
    rating: Optional[float] = None,  # Diterima tapi diabaikan (IndoBERT only)
    rating_weight: float = 1.5,       # Diterima tapi diabaikan (kompatibilitas)
) -> Tuple[str, float]:
    """
    Klasifikasi sentimen satu teks menggunakan IndoBERT.

    Args:
        text: teks ulasan (raw atau lightly cleaned)
        rating: tidak digunakan (diabaikan, hanya untuk kompatibilitas API)
        rating_weight: tidak digunakan (kompatibilitas)

    Returns:
        (label, score) dimana:
            label  in {"positive", "neutral", "negative"}
            score  in [0.0, 1.0] (confidence dari model)
    """
    pipe = _get_pipeline()
    cleaned = _light_clean(text)

    if not cleaned:
        return "neutral", 0.0

    result = pipe(cleaned)[0]
    raw_label = result.get("label", "netral")
    score = float(result.get("score", 0.0))

    label = LABEL_MAP.get(raw_label, "neutral")
    return label, round(score, 4)


# =============================================================================
# Fungsi Klasifikasi Batch (untuk DataFrame)
# =============================================================================
def _batch_predict(texts: List[str]) -> List[Tuple[str, float]]:
    """
    Jalankan inferensi IndoBERT secara batch.

    Args:
        texts: list teks yang sudah di-light-clean

    Returns:
        List of (label, score)
    """
    pipe = _get_pipeline()

    # Ganti teks kosong dengan placeholder agar tidak error
    safe_texts = [t if t.strip() else "biasa" for t in texts]

    results = pipe(safe_texts)

    output = []
    for i, res in enumerate(results):
        raw_label = res.get("label", "netral")
        score = float(res.get("score", 0.0))
        label = LABEL_MAP.get(raw_label, "neutral")

        # Jika teks asli kosong, kembalikan neutral
        if not texts[i].strip():
            output.append(("neutral", 0.0))
        else:
            output.append((label, round(score, 4)))

    return output


# =============================================================================
# Fungsi Utama: Analisis DataFrame
# =============================================================================
def analyze_dataframe(
    df: pd.DataFrame,
    text_col: str = "review_clean",
    rating_col: str = "rating_num",  # Diterima tapi tidak digunakan
) -> pd.DataFrame:
    """
    Tambahkan kolom 'sentiment' dan 'sentiment_score' ke DataFrame
    menggunakan IndoBERT.

    Kolom yang dihasilkan:
        - sentiment       : "positive" | "neutral" | "negative"
        - sentiment_score : confidence score [0.0, 1.0]

    Args:
        df        : DataFrame dengan kolom teks ulasan
        text_col  : nama kolom teks (default: "review_clean")
        rating_col: diabaikan di versi IndoBERT ini (kompatibilitas)

    Returns:
        DataFrame baru dengan kolom tambahan sentiment & sentiment_score.
    """
    df = df.copy()
    total = len(df)
    print(f"[IndoBERT] Memulai sentiment analysis untuk {total:,} ulasan...")
    print(f"[IndoBERT] Menggunakan kolom teks: '{text_col}'")
    print(f"[IndoBERT] Batch size: {BATCH_SIZE} | Max token length: {MAX_LENGTH}")

    # Ambil teks, bersihkan ringan
    raw_texts: List[str] = df[text_col].fillna("").astype(str).tolist()
    cleaned_texts = [_light_clean(t) for t in raw_texts]

    # Inferensi batch dengan progress
    labels: List[str] = []
    scores: List[float] = []

    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False

    batch_iter = range(0, total, BATCH_SIZE)
    if use_tqdm:
        batch_iter = tqdm(batch_iter, desc="[IndoBERT] Inferensi", unit="batch")

    for start in batch_iter:
        end = min(start + BATCH_SIZE, total)
        batch = cleaned_texts[start:end]
        batch_results = _batch_predict(batch)
        for lbl, sc in batch_results:
            labels.append(lbl)
            scores.append(sc)

    df["sentiment"] = labels
    df["sentiment_score"] = scores

    # Statistik distribusi
    dist = df["sentiment"].value_counts()
    print("\n[IndoBERT] Distribusi sentimen hasil prediksi:")
    for lbl, cnt in dist.items():
        pct = cnt / total * 100
        print(f"  {lbl:10s} : {cnt:5,} ({pct:5.1f}%)")

    return df


# =============================================================================
# Test cepat (jalankan langsung: python sentiment_analysis.py)
# =============================================================================
if __name__ == "__main__":
    samples = [
        "tempat cozy nyaman kopi enak pelayan ramah recommended banget",
        "mahal banget pelayanan sangat lama berisik sekali sangat kecewa",
        "lumayan biasa standar harga sesuai tidak istimewa",
        "wifi cepat banyak stopkontak nyaman buat belajar kerja",
        "makanannya tidak enak dan tempatnya kotor, tidak akan balik lagi",
        "suasana tenang, kopi enak, harga terjangkau, cocok untuk ngerjain tugas",
    ]

    print("=" * 65)
    print("IndoBERT Sentiment Analysis — Quick Test")
    print(f"Model: {MODEL_NAME}")
    print("=" * 65)

    for text in samples:
        label, score = classify_sentiment(text)
        emoji = {"positive": "✅", "neutral": "➖", "negative": "❌"}.get(label, "?")
        print(f"{emoji} [{label:8s} | conf={score:.4f}] {text!r}")
