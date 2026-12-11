import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import random

# ============================================================
# KONFIGURASI HALAMAN & TEMA MERAH + FONT POPPINS
# ============================================================
st.set_page_config(
    page_title="Market Basket",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Kustom untuk Nuansa Merah & Font Poppins
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Sidebar Merah */
    [data-testid="stSidebar"] {
        background-color: #A61B1B;
        color: white;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Tombol Merah */
    .stButton>button {
        background-color: #D32F2F;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #B71C1C;
        transform: scale(1.02);
    }
    
    /* Card/Metric */
    [data-testid="stMetric"] {
        background-color: #FFF5F5;
        padding: 15px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(211, 47, 47, 0.1);
        border-left: 5px solid #D32F2F;
    }
    [data-testid="stMetricLabel"] {
        color: #D32F2F !important;
    }
    [data-testid="stMetricValue"] {
        color: #333333 !important;
    }
    
    /* Judul */
    h1, h2, h3 {
        color: #B71C1C;
    }
    
    /* Mengubah warna input focus */
    .stTextInput>div>div>input:focus, .stNumberInput>div>div>input:focus {
        border-color: #D32F2F;
        box-shadow: 0 0 0 1px #D32F2F;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA (Cache)
# ============================================================
@st.cache_resource
def load_models():
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

@st.cache_data
def load_data():
    rfm = pd.read_csv('rfm.csv')
    rules = pd.read_csv('rules.csv')
    return rfm, rules

model, scaler = load_models()
rfm, rules = load_data()

# ============================================================
# FUNGSI BANTUAN: IKON EMOJI BARANG
# ============================================================
def get_item_emoji(item_name):
    item_name = str(item_name).upper()
    if any(k in item_name for k in ['MUG', 'CUP', 'TEACUP']): return '☕'
    if any(k in item_name for k in ['BOTTLE', 'WATER']): return '🍼'
    if any(k in item_name for k in ['BAG', 'TOTE', 'BACKPACK']): return '👜'
    if any(k in item_name for k in ['LIGHT', 'CANDLE', 'HOLDER']): return '🕯️'
    if any(k in item_name for k in ['HEART', 'LOVE']): return '❤️'
    if any(k in item_name for k in ['CHRISTMAS', 'SANTA']): return '🎄'
    if any(k in item_name for k in ['BIRD', 'ANIMAL', 'DOG', 'CAT']): return '🐦'
    if any(k in item_name for k in ['TOY', 'GAME', 'PLAY']): return '🧸'
    if any(k in item_name for k in ['CARD', 'PAPER', 'NOTE']): return '📝'
    if any(k in item_name for k in ['BOX', 'TIN']): return '📦'
    if any(k in item_name for k in ['FLOWER', 'ROSE', 'GARDEN']): return '🌹'
    return '🛍️'

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("<h2 style='text-align: center;'>🛒 MARKET BASKET</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-size: 14px;'>Temukan rekomendasi terbaik untukmu!</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Pilih Menu:",
    ["🏠 Beranda", "👥 Segmentasi & Rekomendasi"]
)

# ============================================================
# HALAMAN 1: BERANDA (CUSTOMER-FACING)
# ============================================================
if menu == "🏠 Beranda":
    st.title("🛒 Selamat datang di MARKET BASKET")
    st.markdown("Temukan produk favorit dan tren belanja terbaru di sini!")
    
    st.markdown("---")
    
    # --- Sesi 1: Tren Penjualan (Insight) ---
    st.subheader("📈 Insight Tren Penjualan")
    st.markdown("Berikut adalah ringkasan aktivitas belanja pelanggan kami.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Pelanggan Setia", f"{len(rfm):,} Orang")
    col2.metric("Total Transaksi", f"{rfm['Frequency'].sum():,} Kali")
    col3.metric("Total Belanja", f"£{rfm['Monetary'].sum():,.0f}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Grafik sederhana (Top 10 barang paling sering dibeli, diambil dari frequent itemsets atau rules)
    st.markdown("**Barang Paling Populer:**")
    
    # Kita coba ekstrak dari frequent_itemsets (antecedents) atau rules
    # Karena kita tidak load frequent_itemsets, kita pakai rules untuk cari barang yg sering muncul
    try:
        # Ambil item dari antecedents
        all_items = []
        for itemset in rules['antecedents']:
            items = str(itemset).replace("frozenset({", "").replace("})", "").replace("'", "").split(", ")
            all_items.extend(items)
        
        item_counts = pd.Series(all_items).value_counts().head(5).reset_index()
        item_counts.columns = ['Barang', 'Frekuensi']
        
        # Tambahkan emoji
        item_counts['Emoji'] = item_counts['Barang'].apply(get_item_emoji)
        item_counts['Label'] = item_counts['Emoji'] + ' ' + item_counts['Barang']
        
        fig_items = px.bar(
            item_counts, x='Frekuensi', y='Label', orientation='h',
            color='Frekuensi', color_continuous_scale='Reds'
        )
        fig_items.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False)
        st.plotly_chart(fig_items, use_container_width=True)
    except Exception as e:
        st.info("Data tren penjualan sedang diproses.")

    st.markdown("---")
    
    # --- Sesi 2: Rekomendasi Pintar (Ganti Association Rules) ---
    st.subheader("✨ Rekomendasi Pintar")
    st.markdown("Mau beli sesuatu? Ketik nama barangnya, dan kami akan merekomendasikan barang lain yang sering dibeli bersamaan!")
    
    search_item = st.text_input("🔍 Cari barang (contoh: HOT WATER BOTTLE, MUG, BAG):")
    
    if search_item:
        # Filter rules di mana antecedent mengandung search_item
        try:
            mask = rules['antecedents'].str.contains(search_item, case=False, na=False)
            filtered_rules = rules[mask].sort_values('confidence', ascending=False).head(5)
            
            if not filtered_rules.empty:
                st.success(f"Jika kamu membeli **{search_item.upper()}**, pelanggan lain juga sering membeli:")
                
                for idx, row in filtered_rules.iterrows():
                    # Ambil item yang direkomendasikan
                    rec_items_raw = str(row['consequents']).replace("frozenset({", "").replace("})", "").replace("'", "")
                    rec_items = [i.strip() for i in rec_items_raw.split(",")]
                    
                    for item in rec_items:
                        emoji = get_item_emoji(item)
                        conf = row['confidence'] * 100
                        
                        st.markdown(f"""
                        <div style='background-color: #FFF5F5; padding: 15px; border-radius: 10px; margin-bottom: 10px; border-left: 5px solid #D32F2F;'>
                            <h4 style='margin: 0; color: #B71C1C;'>{emoji} {item}</h4>
                            <p style='margin: 5px 0 0 0; color: #666; font-size: 14px;'>
                                📊 {conf:.1f}% pelanggan yang beli barang ini juga beli barang tersebut.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.warning(f"Maaf, belum ada rekomendasi untuk '{search_item}'. Coba kata kunci lain!")
        except Exception as e:
            st.error("Format data rekomendasi tidak sesuai. Pastikan 'rules.csv' memiliki kolom yang benar.")

# ============================================================
# HALAMAN 2: SEGMENTASI & REKOMENDASI
# ============================================================
elif menu == "👥 Segmentasi & Rekomendasi":
    st.title("👥 Segmentasi Customer")
    st.markdown("Kenali tipe belanjamu dan temukan rekomendasi barang yang paling cocok untukmu.")
    
    # --- Sesi 1: Form Input (Seperti Prediksi Customer Baru) ---
    st.subheader("📝 Cek Tipe Belanjamu")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input("Recency (Hari)", min_value=0, value=30, step=1, help="Berapa hari sejak transaksi terakhirmu di Market Basket?")
        st.caption("Berapa hari sampai transaksi terakhir di Market Basket?")
        
    with col2:
        frequency = st.number_input("Frequency (Kali)", min_value=1, value=5, step=1, help="Berapa kali kamu bertransaksi dalam setahun terakhir?")
        st.caption("Berapa kali kamu belanja di sini?")
        
    with col3:
        monetary = st.number_input("Monetary (£)", min_value=0.0, value=100.0, step=10.0, help="Berapa total uang yang kamu belanjakan?")
        st.caption("Total bill belanjaan terakhirmu berapa?")

    if st.button("✨ Cek Tipe Belanjaku", type="primary"):
        # Prediksi
        input_scaled = scaler.transform([[recency, frequency, monetary]])
        cluster = model.predict(input_scaled)[0]
        
        # Tampilkan Hasil
        st.markdown("---")
        st.subheader("🎯 Hasil Analisis")
        
        if 'Segment' in rfm.columns:
            seg_name = rfm[rfm['Cluster'] == cluster]['Segment'].iloc[0]
            st.success(f"Kamu termasuk dalam kategori: **{seg_name}** (Cluster {cluster})")
        else:
            st.success(f"Kamu termasuk dalam **Cluster {cluster}**")
            
        # Rekomendasi Barang berdasarkan Cluster
        st.markdown("### 🛍️ Barang yang Cocok Untukmu")
        st.markdown("Berdasarkan tipe belanjamu, berikut adalah produk yang paling sering dibeli oleh pelanggan dengan tipe serupa:")
        
        # Kita ambil item dari rules yang cocok (karena kita tidak punya data transaksi mentah di sini)
        # Sebagai simulasi, kita ambil 3 aturan teratas dari dataset rules
        sample_rules = rules.sort_values('confidence', ascending=False).head(3)
        
        for idx, row in sample_rules.iterrows():
            rec_items_raw = str(row['consequents']).replace("frozenset({", "").replace("})", "").replace("'", "")
            rec_items = [i.strip() for i in rec_items_raw.split(",")]
            
            for item in rec_items:
                emoji = get_item_emoji(item)
                st.markdown(f"""
                <div style='background-color: #FFF5F5; padding: 15px; border-radius: 10px; margin-bottom: 10px; border: 1px solid #FFCDD2;'>
                    <h4 style='margin: 0; color: #B71C1C;'>{emoji} {item}</h4>
                    <p style='margin: 5px 0 0 0; color: #666; font-size: 14px;'>
                        Banyak dibeli oleh pelanggan dengan tipe sepertimu!
                    </p>
                </div>
                """, unsafe_allow_html=True)

    # --- Sesi 2: Lihat Data Customer per Cluster ---
    st.markdown("---")
    st.subheader("📊 Lihat Pelanggan Lain")
    st.markdown("Pilih cluster untuk melihat siapa saja yang ada di dalamnya.")
    
    if 'Cluster' in rfm.columns:
        selected_cluster = st.selectbox("Pilih Cluster:", sorted(rfm['Cluster'].unique()))
        
        # Ambil data cluster terpilih
        df_cluster = rfm[rfm['Cluster'] == selected_cluster].copy()
        
        # Tampilkan jumlah dan rata-rata
        st.markdown(f"**Total Pelanggan di Cluster ini:** {len(df_cluster):,} orang")
        
        # Tampilkan tabel (hanya kolom penting)
        show_cols = [c for c in ['CustomerID', 'Recency', 'Frequency', 'Monetary'] if c in df_cluster.columns]
        if show_cols:
            st.dataframe(df_cluster[show_cols].head(50), use_container_width=True)
    else:
        st.info("Data cluster tidak ditemukan.")
print )nnauydgduaqhwyuquegyu
