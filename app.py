import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Dashboard Analisis Retail",
    page_icon="🛍️",
    layout="wide"
)

# ============================================================
# LOAD MODEL & DATA (cache agar tidak reload tiap interaksi)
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
    itemsets = pd.read_csv('frequent_itemsets.csv')
    return rfm, rules, itemsets

model, scaler = load_models()
rfm, rules, itemsets = load_data()

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🛍️ Navigasi")
menu = st.sidebar.radio(
    "Pilih Halaman",
    ["🏠 Beranda", "👥 Segmentasi Customer", "🔗 Association Rules", "🔮 Prediksi Customer Baru"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Dashboard ini menampilkan hasil analisis:\n"
    "- **K-Means** untuk segmentasi customer (RFM)\n"
    "- **Association Rules** untuk rekomendasi produk"
)

# ============================================================
# HALAMAN: BERANDA
# ============================================================
if menu == "🏠 Beranda":
    st.title("🏠 Dashboard Analisis Retail")
    st.markdown("Selamat datang! Dashboard ini menyajikan hasil analisis data transaksi retail.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customer", f"{len(rfm):,}")
    col2.metric("Jumlah Cluster", rfm['Cluster'].nunique() if 'Cluster' in rfm.columns else "-")
    col3.metric("Total Aturan Asosiasi", f"{len(rules):,}")
    col4.metric("Total Frequent Itemsets", f"{len(itemsets):,}")

    st.markdown("---")
    st.subheader("📋 Preview Data RFM")
    st.dataframe(rfm.head(20), use_container_width=True)

    st.subheader("📋 Preview Association Rules")
    st.dataframe(rules.head(20), use_container_width=True)

# ============================================================
# HALAMAN: SEGMENTASI CUSTOMER (K-MEANS)
# ============================================================
elif menu == "👥 Segmentasi Customer":
    st.title("👥 Segmentasi Customer (K-Means)")

    if 'Cluster' not in rfm.columns:
        st.error("Kolom 'Cluster' tidak ditemukan di rfm.csv. Pastikan hasil clustering sudah disimpan.")
        st.stop()

    # Statistik per cluster
    st.subheader("📊 Statistik per Cluster")
    cluster_summary = rfm.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': ['mean', 'count']
    }).round(2)
    cluster_summary.columns = ['Recency (rata-rata)', 'Frequency (rata-rata)',
                                'Monetary (rata-rata)', 'Jumlah Customer']
    st.dataframe(cluster_summary, use_container_width=True)

    # Scatter plot RFM per cluster
    st.subheader("🔍 Visualisasi Cluster")
    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.scatter(
            rfm, x='Recency', y='Frequency', color='Cluster',
            title='Recency vs Frequency',
            labels={'Recency': 'Recency (hari)', 'Frequency': 'Frequency'},
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            rfm, x='Frequency', y='Monetary', color='Cluster',
            title='Frequency vs Monetary',
            labels={'Frequency': 'Frequency', 'Monetary': 'Monetary (total belanja)'},
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Distribusi jumlah customer per cluster
    st.subheader("📈 Distribusi Customer per Cluster")
    cluster_counts = rfm['Cluster'].value_counts().reset_index()
    cluster_counts.columns = ['Cluster', 'Jumlah']
    fig3 = px.bar(cluster_counts, x='Cluster', y='Jumlah', color='Cluster', text='Jumlah')
    st.plotly_chart(fig3, use_container_width=True)

    # Tabel data per cluster
    st.subheader("📋 Data Customer per Cluster")
    selected_cluster = st.selectbox("Pilih Cluster", sorted(rfm['Cluster'].unique()))
    st.dataframe(rfm[rfm['Cluster'] == selected_cluster], use_container_width=True)

# ============================================================
# HALAMAN: ASSOCIATION RULES
# ============================================================
elif menu == "🔗 Association Rules":
    st.title("🔗 Association Rules (Rekomendasi Produk)")

    st.markdown("Aturan asosiasi antar produk berdasarkan **support**, **confidence**, dan **lift**.")

    # Filter
    col1, col2, col3 = st.columns(3)
    with col1:
        min_support = st.slider("Min Support", float(rules['support'].min()),
                                float(rules['support'].max()), float(rules['support'].min()))
    with col2:
        min_confidence = st.slider("Min Confidence", float(rules['confidence'].min()),
                                   float(rules['confidence'].max()), float(rules['confidence'].min()))
    with col3:
        min_lift = st.slider("Min Lift", float(rules['lift'].min()),
                             float(rules['lift'].max()), float(rules['lift'].min()))

    filtered = rules[
        (rules['support'] >= min_support) &
        (rules['confidence'] >= min_confidence) &
        (rules['lift'] >= min_lift)
    ].sort_values('lift', ascending=False)

    st.markdown(f"**{len(filtered):,} aturan** cocok dengan filter.")

    # Tabel
    st.subheader("📋 Tabel Association Rules")
    show_cols = [c for c in ['antecedents', 'consequents', 'support', 'confidence', 'lift'] if c in filtered.columns]
    st.dataframe(filtered[show_cols], use_container_width=True)

    # Top 10 rules by lift
    st.subheader("🏆 Top 10 Aturan berdasarkan Lift")
    top10 = filtered.head(10).copy()
    top10['rule'] = top10['antecedents'].astype(str) + ' → ' + top10['consequents'].astype(str)
    fig = px.bar(top10, x='lift', y='rule', orientation='h',
                 color='confidence', title='Top 10 Rules by Lift')
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

    # Pencarian item
    st.subheader("🔍 Cari Aturan berdasarkan Item")
    search = st.text_input("Masukkan nama item (contoh: HOT WATER BOTTLE)")
    if search:
        mask = (rules['antecedents'].str.contains(search, case=False, na=False) |
                rules['consequents'].str.contains(search, case=False, na=False))
        st.dataframe(rules[mask][show_cols], use_container_width=True)

# ============================================================
# HALAMAN: PREDIKSI CUSTOMER BARU
# ============================================================
elif menu == "🔮 Prediksi Customer Baru":
    st.title("🔮 Prediksi Segmentasi Customer Baru")
    st.markdown("Masukkan nilai RFM customer baru, lalu sistem akan memprediksi cluster-nya.")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input("Recency (hari sejak transaksi terakhir)", min_value=0, value=30)
    with col2:
        frequency = st.number_input("Frequency (jumlah transaksi)", min_value=1, value=5)
    with col3:
        monetary = st.number_input("Monetary (total belanja)", min_value=0.0, value=100.0)

    if st.button("🔮 Prediksi Cluster", type="primary"):
        # Scaling input
        input_scaled = scaler.transform([[recency, frequency, monetary]])
        cluster = model.predict(input_scaled)[0]

        st.success(f"Customer diprediksi masuk **Cluster {cluster}**")

        # Tampilkan karakteristik cluster tersebut
        if 'Cluster' in rfm.columns:
            cluster_data = rfm[rfm['Cluster'] == cluster]
            st.markdown(f"**Karakteristik Cluster {cluster}:**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Rata-rata Recency", f"{cluster_data['Recency'].mean():.1f} hari")
            col2.metric("Rata-rata Frequency", f"{cluster_data['Frequency'].mean():.1f}")
            col3.metric("Rata-rata Monetary", f"{cluster_data['Monetary'].mean():.2f}")
            st.metric("Jumlah Customer di Cluster Ini", f"{len(cluster_data):,}")

            st.info("💡 Bandingkan nilai input kamu dengan rata-rata cluster di atas untuk memahami segmen customer.")
