import os
import re
import time
from collections import Counter

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
import streamlit as st
import torch
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from google import genai
from google.genai import types
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from wordcloud import WordCloud

# ==========================================
# 1. KONFIGURASI HALAMAN & API KEY
# ==========================================
st.set_page_config(
    page_title="Dashboard Analisis Sentimen Produk Digital",
    page_icon="📊",
    layout="wide",
)

st.title("Dashboard Analisis Sentimen Ulasan Produk Digital")
st.write("Analisis data anda dengan klasifikasi **SVM (LinearSVC)** atau **IndoBERT**, serta ringkas keluhan pengguna secara otomatis.")

HF_MODEL_ID = "Kazuree/indobert-sentiment-produk-digital"
ID2LABEL = {0: "Positif", 1: "Netral", 2: "Negatif"}

# Inisialisasi Gemini Client menggunakan Streamlit Secrets
gemini_client = None
try:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
        gemini_client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    else:
        st.sidebar.warning("GEMINI_API_KEY belum diatur di Streamlit Secrets.")
except Exception:
    st.sidebar.warning("GEMINI_API_KEY belum diatur di Streamlit Secrets.")


# ==========================================
# 2. VALIDASI ASET & CACHING MODEL (SVM + INDOBERT)
# ==========================================
REQUIRED_FILES = [
    "svm_sentiment_model.pkl",
    "tfidf_vectorizer_dashboard.pkl",
    "colloquial-indonesian-lexicon.csv",
    "stopwordbahasa.csv",
]

missing_files = [f for f in REQUIRED_FILES if not os.path.exists(f)]
if missing_files:
    st.error(
        f"File berikut tidak ditemukan di repositori: **{', '.join(missing_files)}**. "
        "Pastikan semua file model dan kamus berada di folder utama GitHub."
    )
    st.stop()


@st.cache_resource
def load_svm_models():
    svm_model = joblib.load("svm_sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer_dashboard.pkl")

    known_root_words = set()
    if hasattr(tfidf, "transformer_list"):
        for name, trans in tfidf.transformer_list:
            if hasattr(trans, "_tfidf") and not hasattr(trans._tfidf, "_idf_diag"):
                idf = trans._tfidf.__dict__.get("idf_")
                if idf is not None:
                    trans._tfidf._idf_diag = sp.diags(
                        idf, offsets=0, shape=(len(idf), len(idf)), format="csr", dtype=idf.dtype
                    )
            if name == "word_tfidf" and hasattr(trans, "vocabulary_"):
                known_root_words = {term for term in trans.vocabulary_.keys() if " " not in term}

    return svm_model, tfidf, known_root_words


@st.cache_resource(show_spinner="Memuat model IndoBERT dari Hugging Face...")
def load_indobert_model():
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        HF_MODEL_ID, low_cpu_mem_usage=True
    )
    bert_model.eval()
    return tokenizer, bert_model


@st.cache_resource
def setup_nlp():
    stemmer = StemmerFactory().create_stemmer()

    df_slang = pd.read_csv("colloquial-indonesian-lexicon.csv").dropna(subset=["slang", "formal"])
    slang_dict = dict(
        zip(
            df_slang["slang"].astype(str).str.strip().str.lower(),
            df_slang["formal"].astype(str).str.strip().str.lower(),
        )
    )

    general_digital_slang = {
        "apk": "aplikasi", "app": "aplikasi", "apps": "aplikasi",
        "gbs": "tidak bisa", "gabisa": "tidak bisa", "gakbisa": "tidak bisa",
        "lemot": "lambat", "lelet": "lambat", "lola": "lambat",
        "bug": "eror", "ngebug": "eror", "error": "eror", "err": "eror",
        "fc": "keluar sendiri", "forceclose": "keluar sendiri",
        "lag": "lambat", "ngelag": "lambat", "ngelagg": "lambat",
        "min": "admin", "dev": "pengembang", "up": "perbarui", "update": "perbarui",
        "mantul": "mantap betul", "rekomen": "rekomendasi", "worth": "layak",
        "vc": "panggilan video", "tc": "tes kontak", "sw": "status", "wa": "whatsapp",
        "tf": "transfer", "trf": "transfer", "cs": "layanan pelanggan",
        "ongkir": "ongkos kirim", "co": "checkout", "verif": "verifikasi",
        "topup": "isi saldo", "acc": "setuju", "cancel": "batal",
        "tt": "tiktok", "vt": "video tiktok", "vid": "video", "vidio": "video",
        "fyp": "rekomendasi", "komen": "komentar", "koment": "komentar",
        "dm": "pesan", "uplod": "unggah", "upload": "unggah", "post": "unggah",
        "ban": "blokir", "banned": "blokir", "keban": "blokir", "blok": "blokir",
        "buffering": "lambat", "bufer": "lambat", "live": "siaran langsung",
    }
    slang_dict.update(general_digital_slang)

    df_stop = pd.read_csv("stopwordbahasa.csv", header=None)
    stopwords_raw = set(df_stop[0].astype(str).str.strip().str.lower().tolist())

    kata_negasi = {
        "tidak", "bukan", "jangan", "kurang", "belum", "enggak",
        "ga", "gak", "gk", "nggak", "ngga", "tdk", "tak", "kagak", "tanpa"
    }
    stop_words = stopwords_raw - kata_negasi
    stopwords_visual = stopwords_raw | kata_negasi | {
        "aplikasi", "app", "apk", "nya", "sih", "ya", "dong", "aja", "saja",
        "yg", "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk"
    }

    patterns = {
        "url": re.compile(r"http\S+|www\.\S+"),
        "mention": re.compile(r"@\w+|#\w+"),
        "clean": re.compile(r"[^a-zA-Z\s]"),
        "repeat": re.compile(r"(.)\1{2,}"),
    }
    return stemmer, slang_dict, stop_words, stopwords_visual, patterns


@st.cache_resource
def get_stem_cache():
    return dict(joblib.load("stem_dict.pkl")) if os.path.exists("stem_dict.pkl") else {}


svm_model, tfidf, known_root_words = load_svm_models()
stemmer, slang_dict, stop_words, stopwords_visual, patterns = setup_nlp()
stem_cache = get_stem_cache()
HAS_PRECOMPUTED_STEM = os.path.exists("stem_dict.pkl")


# ==========================================
# 3. FUNGSI PREPROCESSING & PREDIKSI (SVM & INDOBERT)
# ==========================================
def read_uploaded_csv(file_obj):
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            file_obj.seek(0)
            df_try = pd.read_csv(file_obj, encoding=enc)
            if df_try.shape[1] == 1:
                file_obj.seek(0)
                df_semi = pd.read_csv(file_obj, encoding=enc, sep=";")
                if df_semi.shape[1] > 1:
                    return df_semi
            return df_try
        except Exception:
            continue
    file_obj.seek(0)
    return pd.read_csv(file_obj, errors="replace")


def normalize_text_tokens(text):
    if pd.isna(text) or str(text).strip() == "":
        return [], []

    text = str(text).lower()
    text = patterns["url"].sub(" ", text)
    text = patterns["mention"].sub(" ", text)
    text = patterns["repeat"].sub(r"\1", text)
    text = patterns["clean"].sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens_sum, tokens_cls = [], []
    for word in text.split():
        word_normal = slang_dict.get(word, word)
        tokens_sum.append(word_normal)
        for sub_word in word_normal.split():
            if len(sub_word) > 1 and sub_word not in stop_words:
                tokens_cls.append(sub_word)

    return tokens_cls, tokens_sum


def preprocess_batch_fast(raw_texts):
    """Preprocessing jalur klasik untuk SVM, WordCloud, dan Summarization."""
    parsed_docs = [normalize_text_tokens(t) for t in raw_texts]
    token_counts = Counter(w for cls_tok, _ in parsed_docs for w in cls_tok)
    min_freq = 1 if (HAS_PRECOMPUTED_STEM or len(raw_texts) < 2000) else 3

    for word, freq in token_counts.items():
        if freq >= min_freq and len(word) <= 25 and word not in known_root_words and word not in stem_cache:
            stem_cache[word] = stemmer.stem(word)

    teks_cls, teks_sum = [], []
    for cls_tok, sum_tok in parsed_docs:
        stemmed = [w if w in known_root_words else stem_cache.get(w, w) for w in cls_tok]
        teks_cls.append(" ".join(stemmed))
        teks_sum.append(" ".join(sum_tok))

    return teks_cls, teks_sum


def clean_for_indobert(text):
    """Pembersihan ringan untuk IndoBERT (tanpa stemming & tanpa hapus stopword)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+|@\w+|#\w+", " ", text)
    text = re.sub(r"[^\w\s.,!?\'\"-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_indobert_batch(texts, batch_size=32, show_progress=True):
    """Prediksi batch IndoBERT dengan progress bar agar ringan di CPU."""
    tokenizer, bert_model = load_indobert_model()
    preds, confs = [], []
    total = len(texts)
    progress_bar = st.progress(0, text="Memproses prediksi IndoBERT...") if show_progress else None

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=160)
        with torch.no_grad():
            logits = bert_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            batch_conf, batch_idx = torch.max(probs, dim=-1)

        preds.extend([ID2LABEL[int(idx)] for idx in batch_idx])
        confs.extend([float(c) for c in batch_conf])

        if progress_bar:
            progress_bar.progress(min((i + batch_size) / total, 1.0))

    if progress_bar:
        progress_bar.empty()
    return preds, confs


def detect_default_columns(columns):
    cols_lower = [c.lower() for c in columns]
    text_idx = next(
        (i for cand in ["content", "review", "ulasan", "komentar", "text", "teks", "comment"]
         for i, c in enumerate(cols_lower) if cand in c),
        0,
    )
    date_idx = next(
        (i + 1 for cand in ["at", "date", "tanggal", "time", "waktu", "created"]
         for i, c in enumerate(cols_lower) if cand == c or cand in c),
        0,
    )
    return text_idx, date_idx


# ==========================================
# 4. NAVIGASI TAB: ANALISIS CSV & PERBANDINGAN LANGSUNG
# ==========================================
tab_csv, tab_compare = st.tabs(["Analisis File CSV", "Uji Kalimat dan Bandingkan Model"])

# --- TAB 2: UJI TEKS TUNGGAL (SVM vs INDOBERT) ---
with tab_compare:
    st.subheader("Perbandingan Prediksi Real-Time: SVM vs. IndoBERT")
    st.caption("Uji kalimat yang mengandung negasi, konteks, atau sarkasme untuk melihat perbedaan kedua model secara langsung.")

    contoh_teks = st.text_area(
        "Masukkan teks ulasan pengguna:",
        value="Aplikasinya sih bagus tampilannya, tapi pas mau transfer saldo malah error terus dan akun keblokir.",
        height=100,
    )

    if st.button("Bandingkan Kedua Model", type="primary"):
        if not contoh_teks.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        else:
            # 1. Prediksi SVM
            t0_svm = time.perf_counter()
            cls_single, _ = preprocess_batch_fast([contoh_teks])
            if cls_single[0].strip() == "":
                pred_svm = "Tidak Terdeteksi (Kosong)"
            else:
                pred_svm = svm_model.predict(tfidf.transform(cls_single))[0]
            ms_svm = (time.perf_counter() - t0_svm) * 1000

            # 2. Prediksi IndoBERT
            t0_bert = time.perf_counter()
            bert_clean = clean_for_indobert(contoh_teks)
            preds_b, confs_b = predict_indobert_batch([bert_clean], batch_size=1, show_progress=False)
            pred_bert, conf_bert = preds_b[0], confs_b[0] * 100
            ms_bert = (time.perf_counter() - t0_bert) * 1000

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### 🔹 SVM (`LinearSVC` + TF-IDF)")
                st.metric("Hasil Prediksi", pred_svm)
                st.caption(f"Waktu komputasi: **{ms_svm:.2f} ms** | Input: `{cls_single[0]}`")
            with c2:
                st.markdown("#### 🔸 Fine-Tuned `IndoBERT`")
                st.metric("Hasil Prediksi", f"{pred_bert} ({conf_bert:.1f}%)")
                st.caption(f"Waktu komputasi: **{ms_bert:.2f} ms** | Input: `{bert_clean}`")

# --- TAB 1: ANALISIS BATCH CSV ---
with tab_csv:
    uploaded_file = st.file_uploader("Unggah file CSV Ulasan", type=["csv"])

    if uploaded_file is not None:
        df = read_uploaded_csv(uploaded_file)
        st.success(f"File berhasil diunggah! Total data: **{len(df):,}** baris.")

        with st.expander("Pratinjau Data (5 Baris Pertama)", expanded=False):
            st.dataframe(df.head(), use_container_width=True)

        default_text_idx, default_date_idx = detect_default_columns(df.columns)

        col_m, col_k1, col_k2 = st.columns([1.2, 1, 1])
        with col_m:
            model_pilihan = st.radio(
                "Pilih Model Klasifikasi:",
                ["SVM (LinearSVC)", "IndoBERT (Hugging Face)"],
                horizontal=True,
            )
        with col_k1:
            kolom_teks = st.selectbox("Kolom teks ulasan (Wajib):", df.columns, index=default_text_idx)
        with col_k2:
            opsi_tanggal = ["-- Tidak Ada / Lewati --"] + list(df.columns)
            kolom_tanggal = st.selectbox("Kolom tanggal (Opsional):", opsi_tanggal, index=default_date_idx)

        batas_baris = len(df)
        if model_pilihan == "IndoBERT (Hugging Face)" and len(df) > 200:
            batas_baris = st.slider(
                "Batas maksimal baris untuk IndoBERT (disarankan 100–300 baris di server CPU agar cepat):",
                min_value=50,
                max_value=min(len(df), 1000),
                value=min(len(df), 200),
                step=50,
            )

        if st.button("Mulai Analisis", type="primary"):
            with st.spinner(f"Memproses ulasan menggunakan {model_pilihan}..."):
                start_time = time.perf_counter()
                df_proc = df.head(batas_baris).copy()
                raw_series = df_proc[kolom_teks].fillna("").astype(str)

                unique_texts = raw_series.unique().tolist()
                u_cls, u_sum = preprocess_batch_fast(unique_texts)
                map_cls = dict(zip(unique_texts, u_cls))
                map_sum = dict(zip(unique_texts, u_sum))

                if model_pilihan == "SVM (LinearSVC)":
                    valid_unique = [(t, c) for t, c in zip(unique_texts, u_cls) if c.strip() != ""]
                    if valid_unique:
                        u_raw_v, u_cls_v = zip(*valid_unique)
                        u_preds = svm_model.predict(tfidf.transform(list(u_cls_v)))
                        map_pred = dict(zip(u_raw_v, u_preds))
                    else:
                        map_pred = {}
                else:
                    u_bert = [clean_for_indobert(t) for t in unique_texts]
                    valid_unique = [(t, b) for t, b in zip(unique_texts, u_bert) if b != ""]
                    if valid_unique:
                        u_raw_v, u_bert_v = zip(*valid_unique)
                        u_preds, _ = predict_indobert_batch(list(u_bert_v), batch_size=32)
                        map_pred = dict(zip(u_raw_v, u_preds))
                    else:
                        map_pred = {}

                if not map_pred:
                    st.warning("Tidak ditemukan teks ulasan valid setelah pembersihan.")
                    st.session_state.pop("hasil_analisis", None)
                else:
                    df_proc["teks_klasifikasi"] = raw_series.map(map_cls)
                    df_proc["teks_summarization"] = raw_series.map(map_sum)
                    df_proc["Prediksi_Sentimen"] = raw_series.map(map_pred)

                    df_valid = df_proc[df_proc["Prediksi_Sentimen"].notna()].copy()
                    st.session_state["hasil_analisis"] = {
                        "df_valid": df_valid,
                        "kolom_teks": kolom_teks,
                        "kolom_tanggal": kolom_tanggal,
                        "model_used": model_pilihan,
                        "ai_summary": None,
                        "elapsed_sec": time.perf_counter() - start_time,
                    }

        # ==========================================
        # 5. VISUALISASI & AI SUMMARIZATION
        # ==========================================
        if "hasil_analisis" in st.session_state:
            hasil = st.session_state["hasil_analisis"]
            df_valid = hasil["df_valid"]
            kolom_teks_aktif = hasil["kolom_teks"]
            kolom_tanggal_aktif = hasil["kolom_tanggal"]

            st.divider()
            st.subheader(f"Ringkasan Hasil Analisis ({hasil['model_used']})")
            st.caption(
                f"Selesai memproses **{len(df_valid):,}** ulasan valid dalam **{hasil['elapsed_sec']:.2f} detik**."
            )

            counts = df_valid["Prediksi_Sentimen"].value_counts()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Ulasan Valid", f"{len(df_valid):,}")
            m2.metric("Positif", f"{int(counts.get('Positif', 0)):,}")
            m3.metric("Netral", f"{int(counts.get('Netral', 0)):,}")
            m4.metric("Negatif", f"{int(counts.get('Negatif', 0)):,}")

            st.write("")
            color_map = {"Positif": "#66b3ff", "Negatif": "#ff9999", "Netral": "#ffcc99"}
            col1, col2 = st.columns(2)

            with col1:
                colors = [color_map.get(x, "#cccccc") for x in counts.index]
                fig1, ax1 = plt.subplots(figsize=(6, 5))
                ax1.pie(
                    counts,
                    autopct="%1.1f%%",
                    pctdistance=0.8,
                    colors=colors,
                    startangle=90,
                    wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
                    textprops={"fontsize": 9, "fontweight": "bold"},
                )
                ax1.set_title("Proporsi Sentimen Pelanggan", fontsize=12, fontweight="bold")
                ax1.legend(counts.index, loc="center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
                fig1.tight_layout()
                st.pyplot(fig1, use_container_width=True)
                plt.close(fig1)

            df_negatif = df_valid[df_valid["Prediksi_Sentimen"] == "Negatif"].copy()
            with col2:
                if not df_negatif.empty:
                    kata_neg = [
                        w.lower()
                        for w in " ".join(df_negatif["teks_klasifikasi"].astype(str)).split()
                        if w.lower() not in stopwords_visual and len(w) > 2
                    ]
                    if kata_neg:
                        df_keluhan = pd.DataFrame(Counter(kata_neg).most_common(10), columns=["Kata Kunci", "Frekuensi"])
                        fig2, ax2 = plt.subplots(figsize=(6, 5))
                        sns.barplot(
                            x="Frekuensi", y="Kata Kunci", hue="Kata Kunci",
                            data=df_keluhan, palette="Reds_r", legend=False, ax=ax2
                        )
                        ax2.set_title("Top 10 Fokus Keluhan Utama", fontsize=12, fontweight="bold")
                        ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                        sns.despine(ax=ax2)
                        fig2.tight_layout()
                        st.pyplot(fig2, use_container_width=True)
                        plt.close(fig2)
                    else:
                        st.info("Tidak cukup kata kunci keluhan untuk ditampilkan.")
                else:
                    st.info("Tidak ada keluhan signifikan terdeteksi.")

            if kolom_tanggal_aktif != "-- Tidak Ada / Lewati --":
                st.divider()
                st.subheader("Tren Sentimen Ulasan per Bulan")
                df_ts = df_valid.copy()
                df_ts["_tgl"] = pd.to_datetime(df_ts[kolom_tanggal_aktif], errors="coerce")
                df_ts = df_ts.dropna(subset=["_tgl"])

                if not df_ts.empty:
                    df_ts["Bulan"] = df_ts["_tgl"].dt.to_period("M").astype(str)
                    tren = df_ts.groupby(["Bulan", "Prediksi_Sentimen"]).size().unstack(fill_value=0).sort_index()

                    fig_ts, ax_ts = plt.subplots(figsize=(12, 4.5))
                    line_colors = {"Positif": "#3399ff", "Negatif": "#ff6666", "Netral": "#ffaa44"}
                    for s in ["Positif", "Negatif", "Netral"]:
                        if s in tren.columns:
                            ax_ts.plot(
                                tren.index, tren[s], marker="o", linewidth=2.2,
                                label=s, color=line_colors[s]
                            )
                    ax_ts.set_title("Perkembangan Jumlah Ulasan per Bulan", fontsize=12)
                    ax_ts.set_ylabel("Jumlah Ulasan")
                    ax_ts.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                    ax_ts.grid(axis="y", linestyle="--", alpha=0.4)
                    ax_ts.legend(title="Sentimen", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
                    plt.setp(ax_ts.get_xticklabels(), rotation=45, ha="right")
                    sns.despine(ax=ax_ts)
                    fig_ts.tight_layout()
                    st.pyplot(fig_ts, use_container_width=True)
                    plt.close(fig_ts)
                else:
                    st.warning(f"Kolom '{kolom_tanggal_aktif}' tidak memiliki format tanggal yang valid.")

            st.divider()
            st.subheader("Word Cloud Kata Kunci Ulasan")
            col_wc1, col_wc2 = st.columns(2)

            for col_target, label_wc, cmap_wc in [
                (col_wc1, "Positif", "Blues"),
                (col_wc2, "Negatif", "Reds"),
            ]:
                with col_target:
                    df_sub_wc = df_valid[df_valid["Prediksi_Sentimen"] == label_wc]
                    kata_wc = [
                        w.lower()
                        for teks in df_sub_wc["teks_klasifikasi"].astype(str)
                        for w in teks.split()
                        if w.lower() not in stopwords_visual and len(w) > 2
                    ]
                    if kata_wc:
                        wc = WordCloud(
                            width=800, height=450, background_color="white",
                            colormap=cmap_wc, max_words=80, collocations=False
                        ).generate(" ".join(kata_wc))
                        fig_wc, ax_wc = plt.subplots(figsize=(6, 4))
                        ax_wc.imshow(wc, interpolation="bilinear")
                        ax_wc.axis("off")
                        ax_wc.set_title(f"Word Cloud Sentimen {label_wc}", fontsize=11)
                        fig_wc.tight_layout()
                        st.pyplot(fig_wc, use_container_width=True)
                        plt.close(fig_wc)
                    else:
                        st.info(f"Tidak cukup kata untuk Word Cloud {label_wc}.")

            # Rangkuman Keluhan AI (Hybrid Sampling: 25 terpanjang + 35 acak)
            if not df_negatif.empty:
                st.divider()
                st.subheader("Rangkuman Keluhan Utama (AI Insight)")

                if gemini_client:
                    if hasil["ai_summary"] is None:
                        with st.spinner("Gemini AI sedang meringkas keluhan pengguna..."):
                            df_neg_unik = df_negatif.drop_duplicates(subset=["teks_summarization"]).copy()
                            df_neg_unik["panjang"] = df_neg_unik["teks_summarization"].str.len()
                            top_25 = df_neg_unik.sort_values(by="panjang", ascending=False).head(25)
                            sisa = df_neg_unik.drop(top_25.index)
                            acak_35 = sisa.sample(n=min(35, len(sisa)), random_state=42)
                            sampel_keluhan = pd.concat([top_25, acak_35])["teks_summarization"].tolist()

                            teks_input = "\n".join([f"- {t}" for t in sampel_keluhan])
                            prompt = f"""Anda adalah analis pengalaman pengguna (UX) dan produk digital.
Ringkas {len(sampel_keluhan)} sampel keluhan pengguna berikut secara objektif, padat, dan faktual.

Aturan ketat:
1. Tulis maksimal 3–4 kalimat dalam satu paragraf eksekutif berbahasa Indonesia formal.
2. Sebutkan maksimal 3–4 masalah teknis atau fitur yang paling dominan dikeluhkan.
3. Jangan menambahkan asumsi atau informasi di luar data ulasan yang diberikan.

Daftar keluhan pengguna:
{teks_input}"""

                            for attempt in range(3):
                                try:
                                    res = gemini_client.models.generate_content(
                                        model="gemini-2.5-flash",
                                        contents=prompt,
                                        config=types.GenerateContentConfig(temperature=0.2),
                                    )
                                    hasil["ai_summary"] = res.text.strip()
                                    break
                                except Exception as e:
                                    if "503" in str(e) and attempt < 2:
                                        time.sleep(2)
                                    else:
                                        st.error(f"Gagal menghasilkan ringkasan AI: {e}")
                                        break

                    if hasil["ai_summary"]:
                        st.info(hasil["ai_summary"])
                else:
                    st.warning("Konfigurasikan GEMINI_API_KEY di Streamlit Secrets untuk mengaktifkan fitur ini.")

            st.divider()
            st.subheader("Rincian Data Terprediksi")
            kolom_tampil = [kolom_teks_aktif, "teks_klasifikasi", "teks_summarization", "Prediksi_Sentimen"]
            if kolom_tanggal_aktif != "-- Tidak Ada / Lewati --" and kolom_tanggal_aktif != kolom_teks_aktif:
                kolom_tampil.insert(0, kolom_tanggal_aktif)

            st.dataframe(df_valid[kolom_tampil], use_container_width=True)
            st.download_button(
                label="Unduh Hasil Lengkap Prediksi (CSV)",
                data=df_valid.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"hasil_prediksi_{hasil['model_used'].split()[0].lower()}.csv",
                mime="text/csv",
            )
