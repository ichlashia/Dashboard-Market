import ast
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Market Basket | Retail Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. THEME & CUSTOM CSS
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --primary: #B42332;
        --primary-dark: #861B27;
        --primary-soft: #FFF0F1;
        --ink: #20232B;
        --muted: #747985;
        --canvas: #F7F7F9;
        --line: #ECECF0;
        --white: #FFFFFF;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(247,247,249,0.88);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #8F1D2A 0%, #681722 100%);
        border-right: 0;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 10px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.12);
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.5px;
    }

    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }

    p, label, span, div {
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stMetric"] {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 17px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(30, 35, 50, 0.035);
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink) !important;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }

    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(135deg, #B42332 0%, #8F1D2A 100%);
        color: white;
        border: 0;
        border-radius: 11px;
        padding: 0.62rem 1.15rem;
        font-weight: 700;
        min-height: 2.7rem;
        box-shadow: 0 5px 14px rgba(180,35,50,0.16);
        transition: all .18s ease;
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        color: white;
        border: 0;
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(180,35,50,0.22);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] > div,
    [data-testid="stMultiSelect"] > div {
        border-radius: 10px;
    }

    [data-testid="stTabs"] button {
        font-weight: 700;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    .hero {
        background: linear-gradient(115deg, #7E1B27 0%, #B42332 56%, #D45B63 100%);
        padding: 30px 34px;
        border-radius: 22px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 12px 28px rgba(142, 29, 42, .16);
    }

    .hero h1 {
        color: white !important;
        font-size: 2.05rem;
        margin: 0 0 8px 0;
    }

    .hero p {
        color: rgba(255,255,255,.88);
        font-size: 1rem;
        margin: 0;
        max-width: 760px;
    }

    .eyebrow {
        color: #FFE0E3;
        text-transform: uppercase;
        font-size: .72rem;
        letter-spacing: 1.8px;
        font-weight: 800;
        margin-bottom: 9px;
    }

    .section-kicker {
        color: var(--primary);
        text-transform: uppercase;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: 1.3px;
        margin-bottom: 5px;
    }

    .soft-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 5px 18px rgba(30, 35, 50, 0.025);
    }

    .recommend-card {
        background: #FFFFFF;
        border: 1px solid #F0DADD;
        border-left: 5px solid var(--primary);
        border-radius: 15px;
        padding: 17px 19px;
        margin: 9px 0;
        box-shadow: 0 5px 16px rgba(30,35,50,.035);
    }

    .recommend-title {
        font-family: 'Manrope', sans-serif;
        font-size: 1rem;
        font-weight: 800;
        color: #282B33;
        margin-bottom: 7px;
    }

    .recommend-meta {
        color: #737782;
        font-size: .84rem;
    }

    .small-note {
        color: var(--muted);
        font-size: .83rem;
    }

    .sidebar-brand {
        text-align: center;
        padding: 10px 4px 18px 4px;
    }

    .sidebar-brand .brand-icon {
        font-size: 2.2rem;
        margin-bottom: 5px;
    }

    .sidebar-brand .brand-name {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: .8px;
    }

    .sidebar-brand .brand-sub {
        color: rgba(255,255,255,.75);
        font-size: .76rem;
        margin-top: 4px;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. PATHS & ASSET LOADING
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def locate_file(filename: str) -> Path | None:
    """Cari file di folder utama atau folder data/."""
    candidates = [
        BASE_DIR / filename,
        DATA_DIR / filename,
        BASE_DIR / "dashboard_assets" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def read_csv_file(path_string: str) -> pd.DataFrame:
    return pd.read_csv(path_string)


@st.cache_resource(show_spinner=False)
def read_joblib_file(path_string: str):
    return joblib.load(path_string)


def load_optional_csv(filename: str) -> pd.DataFrame:
    path = locate_file(filename)
    if path is None:
        return pd.DataFrame()
    try:
        return read_csv_file(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {filename}: {exc}")
        return pd.DataFrame()


def load_optional_model(filename: str):
    path = locate_file(filename)
    if path is None:
        return None
    try:
        return read_joblib_file(str(path))
    except Exception as exc:
        st.error(f"Gagal membaca {filename}: {exc}")
        return None


rfm = load_optional_csv("rfm.csv")

# Pisahkan aturan global dan aturan per cluster.
# File rules.csv lama tetap didukung, tetapi jenisnya ditentukan dari kolomnya:
# - memiliki kolom Cluster -> aturan per cluster
# - tidak memiliki kolom Cluster -> aturan global
rules_global_raw = load_optional_csv("rules_global.csv")
rules_cluster_raw = load_optional_csv("rules_cluster.csv")
legacy_rules_raw = load_optional_csv("rules.csv")

if not legacy_rules_raw.empty:
    legacy_columns = {str(col).strip().lower() for col in legacy_rules_raw.columns}
    legacy_is_cluster = "cluster" in legacy_columns

    if rules_cluster_raw.empty and legacy_is_cluster:
        rules_cluster_raw = legacy_rules_raw.copy()
    elif rules_global_raw.empty and not legacy_is_cluster:
        rules_global_raw = legacy_rules_raw.copy()

# Model hanya dibutuhkan untuk pelanggan yang belum terdaftar.
kmeans_model = load_optional_model("model.pkl")
scaler = load_optional_model("scaler.pkl")


# ============================================================
# 4. DATA NORMALIZATION & RULE PARSING
# ============================================================
def parse_itemset(value: Any) -> set[str]:
    """
    Mendukung itemset yang tersimpan sebagai:
    - set/frozenset/list/tuple
    - JSON string: ["ITEM A", "ITEM B"]
    - string Python: {'ITEM A', 'ITEM B'}
    - string frozenset: frozenset({'ITEM A', 'ITEM B'})
    """
    if value is None:
        return set()

    if isinstance(value, (set, frozenset, list, tuple)):
        return {str(item).strip() for item in value if str(item).strip()}

    if isinstance(value, float) and np.isnan(value):
        return set()

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return set()

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple, set)):
                return {str(item).strip() for item in parsed if str(item).strip()}
        except Exception:
            pass

    if text.startswith("frozenset(") and text.endswith(")"):
        text = text[len("frozenset("):-1].strip()

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (set, frozenset, list, tuple)):
            return {str(item).strip() for item in parsed if str(item).strip()}
        if isinstance(parsed, str):
            return {parsed.strip()} if parsed.strip() else set()
    except Exception:
        pass

    if " + " in text:
        return {part.strip().strip("'\"") for part in text.split(" + ") if part.strip()}

    return {text.strip("'\"")}


def normalize_rules(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df.columns = [str(col).strip() for col in df.columns]

    rename_map = {}
    if "antecedents" not in df.columns and "antecedent" in df.columns:
        rename_map["antecedent"] = "antecedents"
    if "consequents" not in df.columns and "consequent" in df.columns:
        rename_map["consequent"] = "consequents"
    df = df.rename(columns=rename_map)

    required = {"antecedents", "consequents", "support", "confidence", "lift"}
    missing = required - set(df.columns)
    if missing:
        st.warning(
            "Kolom pada file aturan asosiasi belum lengkap: "
            + ", ".join(sorted(missing))
        )
        return pd.DataFrame()

    df["antecedents"] = df["antecedents"].apply(parse_itemset)
    df["consequents"] = df["consequents"].apply(parse_itemset)

    for col in ["support", "confidence", "lift"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["support", "confidence", "lift"]).copy()
    df = df[
        df["antecedents"].apply(len).isin([1, 2])
        & df["consequents"].apply(len).isin([1, 2])
        & (
            df["antecedents"].apply(len)
            + df["consequents"].apply(len)
            == 3
        )
    ].copy()

    df["rule_type"] = df.apply(
        lambda row: "1 → 2" if len(row["antecedents"]) == 1 else "2 → 1",
        axis=1,
    )

    if "Cluster" in df.columns:
        df["Cluster"] = pd.to_numeric(df["Cluster"], errors="coerce")

    if "Segment" not in df.columns:
        df["Segment"] = np.nan

    return df.reset_index(drop=True)


def normalize_rfm(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw

    df = raw.copy()
    df.columns = [str(col).strip() for col in df.columns]

    aliases = {
        "customerid": "CustomerID",
        "customer_id": "CustomerID",
        "recency": "Recency",
        "frequency": "Frequency",
        "monetary": "Monetary",
        "cluster": "Cluster",
        "segment": "Segment",
    }

    rename = {}
    for col in df.columns:
        key = col.lower().replace(" ", "").replace("-", "_")
        if key in aliases:
            rename[col] = aliases[key]
    df = df.rename(columns=rename)

    required = {"CustomerID", "Recency", "Frequency", "Monetary", "Cluster"}
    missing = required - set(df.columns)
    if missing:
        st.error(
            "Kolom rfm.csv belum lengkap. Kolom yang dibutuhkan: "
            + ", ".join(sorted(required))
        )
        return pd.DataFrame()

    for col in ["CustomerID", "Recency", "Frequency", "Monetary", "Cluster"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["CustomerID", "Recency", "Frequency", "Monetary", "Cluster"]
    ).copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["Cluster"] = df["Cluster"].astype("int64")

    if "Segment" not in df.columns:
        df["Segment"] = df["Cluster"].apply(lambda value: f"Cluster {value}")
    else:
        df["Segment"] = df["Segment"].fillna(
            df["Cluster"].apply(lambda value: f"Cluster {value}")
        )

    return df.reset_index(drop=True)


rules_global = normalize_rules(rules_global_raw)
rules_cluster = normalize_rules(rules_cluster_raw)
rfm = normalize_rfm(rfm)

# Jika nama segmen belum ada di file rules_cluster.csv,
# ambil nama segmen dari file rfm.csv berdasarkan nomor cluster.
if (
    not rules_cluster.empty
    and "Cluster" in rules_cluster.columns
    and not rfm.empty
):
    cluster_segment_map = (
        rfm.groupby("Cluster")["Segment"]
        .agg(
            lambda values: (
                values.mode().iloc[0]
                if not values.mode().empty
                else str(values.iloc[0])
            )
        )
        .to_dict()
    )

    rules_cluster["Segment"] = rules_cluster.apply(
        lambda row: (
            row["Segment"]
            if pd.notna(row["Segment"])
            else cluster_segment_map.get(
                row["Cluster"], f"Cluster {int(row['Cluster'])}"
            )
        ),
        axis=1,
    )


# ============================================================
# 5. COMMON HELPERS
# ============================================================
def format_product_set(items: set[str]) -> str:
    return " + ".join(sorted(items))


def get_item_emoji(item_name: str) -> str:
    name = str(item_name).upper()
    if any(word in name for word in ["MUG", "CUP", "TEACUP"]):
        return "☕"
    if any(word in name for word in ["BOTTLE", "WATER"]):
        return "🍼"
    if any(word in name for word in ["BAG", "TOTE", "BACKPACK"]):
        return "👜"
    if any(word in name for word in ["LIGHT", "CANDLE", "HOLDER"]):
        return "🕯️"
    if any(word in name for word in ["HEART", "LOVE"]):
        return "❤️"
    if any(word in name for word in ["CHRISTMAS", "SANTA"]):
        return "🎄"
    if any(word in name for word in ["BIRD", "ANIMAL", "DOG", "CAT"]):
        return "🐦"
    if any(word in name for word in ["TOY", "GAME", "PLAY"]):
        return "🧸"
    if any(word in name for word in ["CARD", "PAPER", "NOTE"]):
        return "📝"
    if any(word in name for word in ["BOX", "TIN"]):
        return "📦"
    if any(word in name for word in ["FLOWER", "ROSE", "GARDEN"]):
        return "🌹"
    return "🛍️"


def get_segment_name(cluster_id: int) -> str:
    if rfm.empty:
        return f"Cluster {cluster_id}"

    rows = rfm.loc[rfm["Cluster"] == int(cluster_id), "Segment"]
    if rows.empty:
        return f"Cluster {cluster_id}"

    modes = rows.mode()
    return str(modes.iloc[0] if not modes.empty else rows.iloc[0])


def available_products() -> list[str]:
    products: set[str] = set()

    for table in [rules_global, rules_cluster]:
        if table.empty:
            continue
        for values in table["antecedents"]:
            products.update(values)
        for values in table["consequents"]:
            products.update(values)

    return sorted(products)


def rule_table_for_cluster(cluster_id: int) -> pd.DataFrame:
    if rules_cluster.empty or "Cluster" not in rules_cluster.columns:
        return pd.DataFrame()

    return rules_cluster[
        pd.to_numeric(rules_cluster["Cluster"], errors="coerce")
        == int(cluster_id)
    ].copy()


def find_recommendations(
    cluster_id: int,
    selected_products: list[str],
    min_confidence: float = 0.50,
    min_lift: float = 1.00,
    top_n: int = 10,
) -> tuple[pd.DataFrame, str]:
    selected = {
        str(item).strip()
        for item in selected_products
        if str(item).strip()
    }

    if len(selected) not in [1, 2]:
        return pd.DataFrame(), "Input harus berisi satu atau dua produk."

    def match_table(table: pd.DataFrame) -> pd.DataFrame:
        if table is None or table.empty:
            return pd.DataFrame()

        found = table[
            table["antecedents"].apply(lambda items: items == selected)
        ].copy()

        if found.empty:
            return found

        return found[
            (found["confidence"] >= min_confidence)
            & (found["lift"] > min_lift)
        ].copy()

    # Prioritaskan aturan dari segmen pelanggan.
    cluster_table = rule_table_for_cluster(cluster_id)
    matched = match_table(cluster_table)
    source = f"Aturan asosiasi segmen: {get_segment_name(cluster_id)}"

    # Jika aturan segmen tidak cocok atau tidak lolos threshold,
    # gunakan aturan global sebagai alternatif.
    if matched.empty:
        matched = match_table(rules_global)
        source = "Aturan asosiasi global (alternatif)"

    if matched.empty:
        return pd.DataFrame(), source

    matched = matched.sort_values(
        ["confidence", "lift", "support"],
        ascending=[False, False, False],
    )

    matched["_consequent_key"] = matched["consequents"].apply(
        lambda items: tuple(sorted(items))
    )
    matched = matched.drop_duplicates("_consequent_key").head(top_n).copy()

    result = pd.DataFrame(
        {
            "Produk dipilih": matched["antecedents"].apply(format_product_set),
            "Produk rekomendasi": matched["consequents"].apply(format_product_set),
            "Pola": matched["rule_type"],
            "Support": matched["support"],
            "Confidence": matched["confidence"],
            "Lift": matched["lift"],
        }
    )

    return result.reset_index(drop=True), source


def predict_cluster(recency: float, frequency: float, monetary: float) -> int:
    if kmeans_model is None or scaler is None:
        raise RuntimeError(
            "model.pkl atau scaler.pkl belum tersedia. "
            "Tambahkan kedua file hasil training notebook."
        )

    values = np.array([[recency, frequency, monetary]], dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(
            "Nilai RFM harus berupa angka valid dan tidak boleh negatif."
        )

    # Harus sama dengan preprocessing saat training K-Means di notebook.
    # Notebook menggunakan scaler.transform(np.log1p(input_rfm)).
    transformed = scaler.transform(np.log1p(values))
    return int(kmeans_model.predict(transformed)[0])


def render_recommendation_cards(result: pd.DataFrame):
    if result.empty:
        st.warning(
            "Belum ditemukan aturan yang cocok dengan produk pilihan dan batas metrik. "
            "Coba produk lain atau turunkan batas Confidence/Lift."
        )
        return

    st.markdown("#### Rekomendasi untuk keranjangmu")

    for _, row in result.iterrows():
        recommended = str(row["Produk rekomendasi"])
        from html import escape

        product_lines = [
            f"{get_item_emoji(item)} <strong>{escape(item)}</strong>"
            for item in recommended.split(" + ")
        ]
        product_html = " &nbsp; · &nbsp; ".join(product_lines)

        st.markdown(
            f"""
            <div class="recommend-card">
                <div class="recommend-title">{product_html}</div>
                <div class="recommend-meta">
                    Pola {row['Pola']} &nbsp; | &nbsp;
                    Support {row['Support']:.2%} &nbsp; | &nbsp;
                    Confidence {row['Confidence']:.2%} &nbsp; | &nbsp;
                    Lift {row['Lift']:.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_asset_setup_help():
    st.error("File data/model belum ditemukan atau belum terbaca.")
    st.markdown(
        """
        **File yang perlu disiapkan di folder yang sama dengan `app.py`:**

        - `rfm.csv`
        - `rules_global.csv` (aturan global tiga produk)
        - `rules_cluster.csv` (aturan tiga produk untuk seluruh cluster)
        - `model.pkl` (model K-Means hasil notebook)
        - `scaler.pkl` (scaler hasil notebook)

        File CSV juga bisa disimpan di folder `data/` atau `dashboard_assets/`.
        File `rules.csv` lama tetap didukung: jika memiliki kolom `Cluster`,
        file tersebut akan dibaca sebagai aturan per cluster, bukan aturan global.
        """
    )


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">🛍️</div>
            <div class="brand-name">MARKET BASKET</div>
            <div class="brand-sub">Retail Intelligence Dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    page = st.radio(
        "NAVIGASI",
        [
            "🏠  Beranda",
            "👥  Segmentasi Pelanggan",
            "✨  Rekomendasi Produk",
            "🔗  Association Rules",
        ],
        label_visibility="visible",
    )

    st.markdown("---")
    st.caption("Customer Analytics • K-Means • Apriori")
    st.caption("Dashboard analisis perilaku pembelian pelanggan")


# ============================================================
# 7. CHECK REQUIRED TABULAR DATA
# ============================================================
if rfm.empty or (rules_global.empty and rules_cluster.empty):
    st.title("Market Basket Dashboard")
    show_asset_setup_help()
    st.stop()


# ============================================================
# 8. PAGE: HOME / OVERVIEW
# ============================================================
if page == "🏠  Beranda":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">RETAIL CUSTOMER INTELLIGENCE</div>
            <h1>Kenali Pelanggan. Temukan Pola. Beri Rekomendasi.</h1>
            <p>
                Dashboard untuk memahami perilaku belanja pelanggan melalui
                segmentasi RFM dan pola pembelian produk menggunakan K-Means
                Clustering serta Association Rules.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_customers = rfm["CustomerID"].nunique()
    total_transactions = int(rfm["Frequency"].sum())
    total_spending = float(rfm["Monetary"].sum())
    total_segments = rfm["Cluster"].nunique()
    total_global_rules = len(rules_global)
    total_cluster_rules = len(rules_cluster)

    st.markdown('<div class="section-kicker">RINGKASAN DATA</div>', unsafe_allow_html=True)
    st.subheader("Gambaran Umum")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pelanggan", f"{total_customers:,}")
    c2.metric("Akumulasi Transaksi", f"{total_transactions:,}")
    c3.metric("Total Monetary", f"£{total_spending:,.2f}")
    c4.metric("Segmen Pelanggan", f"{total_segments}")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown("### Sebaran Pelanggan per Segmen")
        segment_counts = (
            rfm.groupby("Segment", as_index=False)
            .agg(Jumlah_Pelanggan=("CustomerID", "nunique"))
            .sort_values("Jumlah_Pelanggan", ascending=False)
        )

        fig_segment = px.bar(
            segment_counts,
            x="Jumlah_Pelanggan",
            y="Segment",
            orientation="h",
            text="Jumlah_Pelanggan",
            color="Jumlah_Pelanggan",
            color_continuous_scale=["#F6C9CE", "#B42332"],
        )
        fig_segment.update_layout(
            height=350,
            margin=dict(l=5, r=10, t=15, b=5),
            coloraxis_showscale=False,
            xaxis_title="Jumlah pelanggan",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig_segment.update_traces(textposition="outside")
        st.plotly_chart(fig_segment, use_container_width=True)

    with right:
        st.markdown("### Kontribusi Monetary")
        segment_value = (
            rfm.groupby("Segment", as_index=False)["Monetary"]
            .sum()
            .sort_values("Monetary", ascending=False)
        )

        fig_value = px.pie(
            segment_value,
            names="Segment",
            values="Monetary",
            hole=0.62,
            color_discrete_sequence=[
                "#9E2431", "#D45B63", "#F0A8AE", "#F5D5D8"
            ],
        )
        fig_value.update_layout(
            height=350,
            margin=dict(l=5, r=5, t=15, b=5),
            legend_title="Segmen",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_value, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-kicker">INSIGHT ANALISIS</div>', unsafe_allow_html=True)
    st.subheader("Ringkasan Hasil Metode")

    a, b, c = st.columns(3)
    with a:
        st.markdown(
            f"""
            <div class="soft-card">
                <div style="font-size:1.5rem;">👥</div>
                <h3 style="margin:8px 0 4px 0;">K-Means Clustering</h3>
                <div style="font-size:1.8rem;font-weight:800;color:#B42332;">{total_segments}</div>
                <div class="small-note">Segmen pelanggan terbentuk dari karakteristik RFM.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            f"""
            <div class="soft-card">
                <div style="font-size:1.5rem;">🔗</div>
                <h3 style="margin:8px 0 4px 0;">Association Rules Global</h3>
                <div style="font-size:1.8rem;font-weight:800;color:#B42332;">{total_global_rules:,}</div>
                <div class="small-note">Aturan asosiasi tiga produk dari seluruh transaksi.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            f"""
            <div class="soft-card">
                <div style="font-size:1.5rem;">🎯</div>
                <h3 style="margin:8px 0 4px 0;">Aturan per Segmen</h3>
                <div style="font-size:1.8rem;font-weight:800;color:#B42332;">{total_cluster_rules:,}</div>
                <div class="small-note">Aturan asosiasi yang dihubungkan dengan cluster pelanggan.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Catatan: Akumulasi transaksi dihitung dari penjumlahan Frequency pada data RFM. "
        "Total Monetary mengikuti satuan mata uang pada dataset."
    )


# ============================================================
# 9. PAGE: CUSTOMER SEGMENTATION
# ============================================================
elif page == "👥  Segmentasi Pelanggan":
    st.markdown('<div class="section-kicker">CUSTOMER PROFILING</div>', unsafe_allow_html=True)
    st.title("Segmentasi Pelanggan")
    st.write(
        "Lihat karakteristik setiap kelompok pelanggan berdasarkan Recency, "
        "Frequency, dan Monetary (RFM)."
    )

    segment_options = sorted(rfm["Segment"].dropna().unique().tolist())
    selected_segment = st.selectbox("Pilih segmen pelanggan", segment_options)

    segment_df = rfm[rfm["Segment"] == selected_segment].copy()
    customer_count = segment_df["CustomerID"].nunique()
    share = customer_count / max(rfm["CustomerID"].nunique(), 1) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Pelanggan", f"{customer_count:,}")
    m2.metric("Porsi Pelanggan", f"{share:.1f}%")
    m3.metric("Rata-rata Frequency", f"{segment_df['Frequency'].mean():.2f}")
    m4.metric("Rata-rata Monetary", f"£{segment_df['Monetary'].mean():,.2f}")

    st.markdown("---")
    st.subheader("Karakteristik RFM Segmen")

    profile = segment_df[["Recency", "Frequency", "Monetary"]].agg(
        ["mean", "median"]
    ).T
    profile.columns = ["Rata-rata", "Median"]

    st.dataframe(
        profile.style.format({
            "Rata-rata": "{:,.2f}",
            "Median": "{:,.2f}",
        }),
        use_container_width=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### Sebaran Frequency dan Monetary")
        fig_scatter = px.scatter(
            segment_df,
            x="Frequency",
            y="Monetary",
            hover_data=["CustomerID", "Recency"],
            opacity=0.65,
            color_discrete_sequence=["#B42332"],
        )
        fig_scatter.update_layout(
            height=390,
            xaxis_title="Frequency",
            yaxis_title="Monetary",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        st.markdown("#### Perbandingan Median RFM")
        median_all = (
            rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]]
            .median()
            .reset_index()
        )

        selected_metric = st.selectbox(
            "Pilih metrik untuk dibandingkan",
            ["Recency", "Frequency", "Monetary"],
            key="segment_metric_comparison",
        )

        fig_profile = px.bar(
            median_all,
            x="Segment",
            y=selected_metric,
            color="Segment",
            text_auto=".2f",
            color_discrete_sequence=[
                "#8F1D2A", "#C84B58", "#E9A0A7", "#F2C9CD"
            ],
        )
        fig_profile.update_layout(
            height=390,
            showlegend=False,
            xaxis_title="",
            yaxis_title=f"Median {selected_metric}",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig_profile, use_container_width=True)

    st.markdown("---")
    st.subheader("Data Pelanggan pada Segmen Terpilih")

    display_cols = [
        "CustomerID", "Recency", "Frequency", "Monetary", "Cluster", "Segment"
    ]
    st.dataframe(
        segment_df[display_cols].sort_values(
            "Monetary", ascending=False
        ).head(100),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Tabel menampilkan maksimal 100 pelanggan dengan Monetary tertinggi "
        "pada segmen terpilih."
    )


# ============================================================
# 10. PAGE: PRODUCT RECOMMENDATION
# ============================================================
elif page == "✨  Rekomendasi Produk":
    st.markdown('<div class="section-kicker">PERSONALIZED PRODUCT SUGGESTION</div>', unsafe_allow_html=True)
    st.title("Rekomendasi Produk")
    st.write(
        "Masukkan identitas pelanggan atau nilai RFM, lalu pilih satu atau dua produk "
        "untuk mendapatkan rekomendasi berdasarkan pola pembelian segmen pelanggan."
    )

    if rules_cluster.empty:
        st.warning(
            "Aturan asosiasi per segmen belum tersedia. Rekomendasi akan menggunakan "
            "aturan global jika rules_global.csv sudah tersedia."
        )
    elif not rfm.empty and "Cluster" in rules_cluster.columns:
        available_rule_clusters = set(
            pd.to_numeric(rules_cluster["Cluster"], errors="coerce").dropna().astype(int)
        )
        all_customer_clusters = set(rfm["Cluster"].dropna().astype(int))
        missing_clusters = sorted(all_customer_clusters - available_rule_clusters)
        if missing_clusters:
            if rules_global.empty:
                st.warning(
                    "Aturan per segmen belum tersedia untuk Cluster "
                    + ", ".join(map(str, missing_clusters))
                    + ". Tambahkan rules_cluster.csv hasil ekspor lengkap dan rules_global.csv "
                    "agar rekomendasi untuk semua segmen dapat berjalan."
                )
            else:
                st.info(
                    "Aturan per segmen belum tersedia untuk Cluster "
                    + ", ".join(map(str, missing_clusters))
                    + ". Untuk cluster tersebut, aplikasi akan menggunakan aturan global."
                )

    mode = st.radio(
        "Pilih jenis pelanggan",
        ["Pelanggan terdaftar", "Pelanggan belum terdaftar"],
        horizontal=True,
    )

    products = available_products()
    if not products:
        st.error("Daftar produk belum tersedia dari file Association Rules.")
        st.stop()

    st.markdown("---")
    input_col, setting_col = st.columns([1.35, 0.65], gap="large")

    with setting_col:
        st.markdown("### Pengaturan rekomendasi")
        min_confidence = st.slider(
            "Minimum Confidence",
            min_value=0.10,
            max_value=1.00,
            value=0.50,
            step=0.05,
            format="%.2f",
        )
        min_lift = st.number_input(
            "Minimum Lift (aturan yang dipakai harus lebih besar dari nilai ini)",
            min_value=0.0,
            value=1.0,
            step=0.5,
        )
        top_n = st.select_slider(
            "Jumlah rekomendasi maksimum",
            options=[3, 5, 10, 15],
            value=5,
        )
        st.markdown(
            '<div class="small-note">Rekomendasi menggunakan aturan tiga produk: '
            '1 produk → 2 produk atau 2 produk → 1 produk.</div>',
            unsafe_allow_html=True,
        )

    with input_col:
        st.markdown("### 1. Data pelanggan")
        customer_info = None
        predicted_cluster = None

        if mode == "Pelanggan terdaftar":
            customer_id_text = st.text_input(
                "Masukkan CustomerID",
                placeholder="Contoh: 12347",
                help="CustomerID harus tersedia pada file rfm.csv.",
            )

            if customer_id_text.strip():
                try:
                    customer_id = int(float(customer_id_text.strip()))
                    customer_rows = rfm[rfm["CustomerID"] == customer_id]

                    if customer_rows.empty:
                        st.warning("CustomerID tidak ditemukan pada data RFM.")
                    else:
                        customer_row = customer_rows.iloc[0]
                        predicted_cluster = int(customer_row["Cluster"])
                        customer_info = {
                            "CustomerID": customer_id,
                            "Cluster": predicted_cluster,
                            "Segment": customer_row["Segment"],
                            "Recency": customer_row["Recency"],
                            "Frequency": customer_row["Frequency"],
                            "Monetary": customer_row["Monetary"],
                        }
                        st.success(
                            f"Segmen pelanggan: **{customer_row['Segment']}** "
                            f"(Cluster {predicted_cluster})"
                        )
                except ValueError:
                    st.error("CustomerID harus berupa angka.")
        else:
            if kmeans_model is None or scaler is None:
                st.error(
                    "Model K-Means atau scaler belum tersedia. "
                    "Tambahkan model.pkl dan scaler.pkl."
                )

            default_recency = float(rfm["Recency"].median())
            default_frequency = float(rfm["Frequency"].median())
            default_monetary = float(rfm["Monetary"].median())

            r1, r2, r3 = st.columns(3)
            with r1:
                recency = st.number_input(
                    "Recency (hari)",
                    min_value=0.0,
                    value=max(0.0, default_recency),
                    step=1.0,
                )
            with r2:
                frequency = st.number_input(
                    "Frequency (transaksi)",
                    min_value=0.0,
                    value=max(0.0, default_frequency),
                    step=1.0,
                )
            with r3:
                monetary = st.number_input(
                    "Monetary (£)",
                    min_value=0.0,
                    value=max(0.0, default_monetary),
                    step=10.0,
                )

            st.caption(
                "Input RFM ini ditujukan untuk pelanggan yang belum ada di rfm.csv, "
                "tetapi sudah memiliki riwayat transaksi dari sumber lain."
            )

        st.markdown("### 2. Pilih produk")
        selected_products = st.multiselect(
            "Pilih satu atau dua produk yang ingin dibeli",
            options=products,
            max_selections=2,
            placeholder="Ketik untuk mencari nama produk...",
        )

        if len(selected_products) == 1:
            st.info("Pola rekomendasi: **1 produk → 2 produk**")
        elif len(selected_products) == 2:
            st.info("Pola rekomendasi: **2 produk → 1 produk**")
        else:
            st.caption("Pilih satu atau dua produk untuk memulai rekomendasi.")

        run_recommendation = st.button(
            "✨ Cari Rekomendasi Produk",
            type="primary",
            use_container_width=True,
        )

    if run_recommendation:
        if len(selected_products) not in [1, 2]:
            st.warning("Pilih satu atau dua produk terlebih dahulu.")
        elif mode == "Pelanggan terdaftar" and customer_info is None:
            st.warning("Masukkan CustomerID yang valid dan terdaftar.")
        else:
            try:
                if mode == "Pelanggan belum terdaftar":
                    predicted_cluster = predict_cluster(
                        recency, frequency, monetary
                    )
                    customer_info = {
                        "Tipe pelanggan": "Belum terdaftar",
                        "Cluster": predicted_cluster,
                        "Segment": get_segment_name(predicted_cluster),
                        "Recency": recency,
                        "Frequency": frequency,
                        "Monetary": monetary,
                    }

                recommendations, source = find_recommendations(
                    cluster_id=predicted_cluster,
                    selected_products=selected_products,
                    min_confidence=min_confidence,
                    min_lift=min_lift,
                    top_n=top_n,
                )

                st.markdown("---")
                st.markdown(
                    '<div class="section-kicker">HASIL ANALISIS</div>',
                    unsafe_allow_html=True,
                )
                st.subheader("Profil Pelanggan")

                info_cols = st.columns(4)
                info_cols[0].metric("Cluster", str(customer_info["Cluster"]))
                info_cols[1].metric("Segmen", str(customer_info["Segment"]))
                info_cols[2].metric(
                    "Frequency",
                    f"{float(customer_info['Frequency']):,.0f}",
                )
                info_cols[3].metric(
                    "Monetary",
                    f"£{float(customer_info['Monetary']):,.2f}",
                )

                st.caption(f"Sumber aturan: {source}")
                st.markdown("### Produk yang dipilih")
                st.write(
                    " · ".join(
                        f"{get_item_emoji(item)} {item}"
                        for item in selected_products
                    )
                )

                render_recommendation_cards(recommendations)

                if not recommendations.empty:
                    csv_result = recommendations.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Unduh hasil rekomendasi (CSV)",
                        data=csv_result,
                        file_name="hasil_rekomendasi_produk.csv",
                        mime="text/csv",
                    )

            except Exception as exc:
                st.error(f"Rekomendasi belum dapat diproses: {exc}")

    st.markdown("---")
    st.markdown("**Cara membaca hasil rekomendasi**")

    guide1, guide2, guide3 = st.columns(3)
    guide1.info(
        "**Support** — seberapa sering kombinasi produk muncul dalam seluruh transaksi."
    )
    guide2.info(
        "**Confidence** — kemungkinan produk rekomendasi ikut dibeli ketika produk pilihan dibeli."
    )
    guide3.info(
        "**Lift** — seberapa kuat hubungan pembelian produk dibandingkan jika tidak saling berhubungan."
    )


# ============================================================
# 11. PAGE: ASSOCIATION RULES
# ============================================================
elif page == "🔗  Association Rules":
    st.markdown('<div class="section-kicker">PRODUCT PURCHASE PATTERNS</div>', unsafe_allow_html=True)
    st.title("Association Rules")
    st.write(
        "Jelajahi pola pembelian tiga produk dari seluruh transaksi maupun "
        "berdasarkan segmen pelanggan."
    )

    scope = st.radio(
        "Sumber aturan",
        ["Global", "Berdasarkan segmen"],
        horizontal=True,
    )

    if scope == "Global":
        view_rules = rules_global.copy()
    else:
        view_rules = rules_cluster.copy()

    if view_rules.empty:
        st.warning(
            "Data aturan untuk pilihan ini belum tersedia. "
            "Pastikan rules_global.csv dan rules_cluster.csv sudah diekspor dari notebook."
        )
        st.stop()

    filter_cols = st.columns([1, 1, 1, 1.2])

    with filter_cols[0]:
        pattern = st.selectbox(
            "Pola produk",
            ["Semua", "1 → 2", "2 → 1"],
        )

    with filter_cols[1]:
        conf_filter = st.slider(
            "Minimum Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            key="association_conf_filter",
        )

    with filter_cols[2]:
        lift_filter = st.number_input(
            "Minimum Lift",
            min_value=0.0,
            value=1.0,
            step=0.5,
            key="association_lift_filter",
        )

    with filter_cols[3]:
        segment_filter = None
        if scope == "Berdasarkan segmen" and "Segment" in view_rules.columns:
            segments = sorted(
                view_rules["Segment"].dropna().astype(str).unique()
            )
            segment_filter = st.selectbox(
                "Segmen", ["Semua"] + segments
            )

    if pattern != "Semua":
        view_rules = view_rules[view_rules["rule_type"] == pattern]

    view_rules = view_rules[
        (view_rules["confidence"] >= conf_filter)
        & (view_rules["lift"] > lift_filter)
    ].copy()

    if (
        scope == "Berdasarkan segmen"
        and segment_filter
        and segment_filter != "Semua"
    ):
        view_rules = view_rules[
            view_rules["Segment"].astype(str) == segment_filter
        ]

    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah aturan ditampilkan", f"{len(view_rules):,}")
    k2.metric(
        "Rata-rata Confidence",
        f"{view_rules['confidence'].mean():.2%}"
        if not view_rules.empty else "—",
    )
    k3.metric(
        "Rata-rata Lift",
        f"{view_rules['lift'].mean():.2f}"
        if not view_rules.empty else "—",
    )

    if view_rules.empty:
        st.info("Tidak ada aturan yang sesuai dengan filter yang dipilih.")
    else:
        display_rules = view_rules.copy()
        display_rules["Produk dibeli"] = display_rules[
            "antecedents"
        ].apply(format_product_set)
        display_rules["Produk terkait"] = display_rules[
            "consequents"
        ].apply(format_product_set)

        columns = []
        if (
            scope == "Berdasarkan segmen"
            and "Segment" in display_rules.columns
        ):
            columns.append("Segment")

        columns += [
            "rule_type",
            "Produk dibeli",
            "Produk terkait",
            "support",
            "confidence",
            "lift",
        ]

        display_rules = display_rules[columns].rename(
            columns={
                "Segment": "Segmen",
                "rule_type": "Pola",
                "support": "Support",
                "confidence": "Confidence",
                "lift": "Lift",
            }
        ).sort_values(
            ["Lift", "Confidence"],
            ascending=False,
        )

        st.dataframe(
            display_rules.style.format({
                "Support": "{:.2%}",
                "Confidence": "{:.2%}",
                "Lift": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        csv_rules = display_rules.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh tabel aturan (CSV)",
            data=csv_rules,
            file_name="association_rules_filtered.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown("### Panduan membaca metrik")

    g1, g2, g3 = st.columns(3)
    g1.markdown(
        '<div class="soft-card"><b>Support</b><p class="small-note">Persentase transaksi yang memuat kombinasi produk pada aturan.</p></div>',
        unsafe_allow_html=True,
    )
    g2.markdown(
        '<div class="soft-card"><b>Confidence</b><p class="small-note">Peluang produk di sisi kanan aturan ikut dibeli ketika produk di sisi kiri dibeli.</p></div>',
        unsafe_allow_html=True,
    )
    g3.markdown(
        '<div class="soft-card"><b>Lift</b><p class="small-note">Menunjukkan seberapa kuat hubungan pembelian dibandingkan kondisi tanpa hubungan.</p></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 12. FOOTER
# ============================================================
st.markdown(
    """
    <div style="text-align:center;color:#9296A0;font-size:.78rem;padding-top:35px;">
        MARKET BASKET • Customer Segmentation & Product Recommendation
    </div>
    """,
    unsafe_allow_html=True,
)
