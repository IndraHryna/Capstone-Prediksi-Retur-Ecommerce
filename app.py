import datetime as dt
import html

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Retur Pesanan', page_icon='📦', layout='wide')

# ---------- Gaya tampilan ----------
st.markdown("""
<style>
.block-container {padding: 3.5rem clamp(1rem, 3vw, 3rem) 2rem; max-width: 100%;}
/* kolom turun ke baris berikutnya bila layar sempit */
[data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
[data-testid="stColumn"] {min-width: min(100%, 240px); flex: 1 1 240px;}
.hero {background: linear-gradient(120deg, #312e81, #4f46e5 55%, #0e7490);
       border-radius: 18px; padding: clamp(18px, 3vw, 32px); color: #fff; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: clamp(1.4rem, 3vw, 2.2rem); margin: 0; padding: 0;}
.hero p {color: #e0e7ff; margin: 8px 0 16px;}
.chip {display: inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
       padding: 4px 14px; margin: 0 8px 4px 0; font-size: .85rem;}
.hasil {border-radius: 16px; padding: 22px 26px; margin: 8px 0; border: 1px solid;}
.hasil.retur {background: rgba(239,68,68,.10); border-color: rgba(239,68,68,.45);}
.hasil.aman {background: rgba(34,197,94,.10); border-color: rgba(34,197,94,.45);}
.hasil .judul {font-size: 1.35rem; font-weight: 700;}
.hasil .skor {font-size: 2.8rem; font-weight: 800; line-height: 1.2; margin-top: 6px;}
.bar {background: rgba(128,128,128,.25); border-radius: 999px; height: 12px; overflow: hidden;}
.bar div {height: 100%; border-radius: 999px;}
.retur .bar div {background: #ef4444;}
.aman .bar div {background: #22c55e;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 12px 16px;}
[data-testid="stFormSubmitButton"] button {height: 3rem; font-size: 1.05rem; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat():
    return joblib.load('model_retur.joblib')


d = muat()
model, meta = d['model'], d['meta']

LABEL = {'customer_city':'Kota pelanggan', 'product_weight_kg':'Berat produk (kg)',
 'customer_segment':'Segmen pelanggan', 'order_priority':'Prioritas pesanan',
 'delivery_status':'Status pengiriman', 'package_size':'Ukuran paket', 'product_category':'Kategori produk',
 'order_value_band':'Rentang nilai pesanan', 'payment_method':'Metode pembayaran',
 'promised_delivery_days':'Lama kirim dijanjikan (hari)', 'warehouse_processing_hours':'Proses gudang (jam)',
 'shipping_method':'Metode pengiriman', 'customer_rating':'Rating pelanggan (1-5)',
 'delivery_attempts':'Percobaan pengiriman', 'survey_satisfaction_score':'Skor kepuasan survei',
 'order_amount_hike_pct':'Kenaikan nilai pesanan (%)', 'support_contact_count':'Jumlah kontak layanan',
 'locker_distance_km':'Jarak ke loker (km)', 'preferred_contact_channel':'Saluran komunikasi',
 'estimated_monthly_spend_usd':'Estimasi belanja bulanan (USD)', 'zone_type':'Tipe zona asal',
 'zone_area':'Wilayah zona asal', 'has_certification':'Produk bersertifikat',
 'order_month':'Bulan pesanan', 'order_dayofweek':'Hari pesanan'}

# Pengelompokan input. Fitur yang tidak terdaftar otomatis masuk ke "Lainnya".
KELOMPOK = {
    '🛒 Pesanan & Produk': ['product_category', 'product_weight_kg', 'package_size', 'has_certification',
                            'order_value_band', 'order_amount_hike_pct', 'order_priority', 'payment_method'],
    '🚚 Pengiriman': ['shipping_method', 'delivery_status', 'promised_delivery_days',
                      'warehouse_processing_hours', 'delivery_attempts', 'locker_distance_km',
                      'zone_type', 'zone_area'],
    '👤 Pelanggan': ['customer_city', 'customer_segment', 'customer_rating', 'survey_satisfaction_score',
                     'support_contact_count', 'preferred_contact_channel', 'estimated_monthly_spend_usd'],
}


def input_fitur(c, wadah):
    """Buat satu widget input sesuai tipe fitur."""
    info = meta[c]
    if c == 'has_certification':
        return int(wadah.toggle(LABEL[c]))
    if info[0] == 'cat':
        v = wadah.selectbox(LABEL.get(c, c), info[1] + ['tidak diketahui'])
        return np.nan if v == 'tidak diketahui' else v
    _, lo, med, hi, bulat = info
    tipe = int if bulat else float
    return wadah.number_input(LABEL.get(c, c), tipe(lo), tipe(hi), tipe(med))


# ---------- Header ----------
st.markdown(f"""
<div class="hero">
  <h1>📦 Prediksi Pengajuan Retur Pesanan</h1>
  <p>Isi detail pesanan untuk melihat apakah pesanan berpotensi diretur.</p>
  <span class="chip">👨‍🎓 Indra Haryana · A12.2023.07083</span>
  <span class="chip">🤖 Model: {html.escape(str(d['nama']))}</span>
</div>
""", unsafe_allow_html=True)

tab_prediksi, tab_model = st.tabs(['🔮 Prediksi', '📊 Performa Model'])

# ---------- Tab prediksi ----------
with tab_prediksi:
    with st.form('input'):
        tgl = st.date_input('📅 Tanggal pesanan', dt.date(2026, 6, 1))
        nilai = {'order_month': tgl.month, 'order_dayofweek': tgl.weekday()}
        sisa = [c for c in meta if c not in nilai]

        kelompok = {judul: [c for c in daftar if c in sisa] for judul, daftar in KELOMPOK.items()}
        terdaftar = {c for daftar in kelompok.values() for c in daftar}
        kelompok['⚙️ Lainnya'] = [c for c in sisa if c not in terdaftar]

        for judul, daftar in kelompok.items():
            if not daftar:
                continue
            with st.container(border=True):
                st.markdown(f'#### {judul}')
                kolom = st.columns(4)
                for i, c in enumerate(daftar):
                    nilai[c] = input_fitur(c, kolom[i % 4])

        kirim = st.form_submit_button('🔍 Prediksi Sekarang', type='primary', width='stretch')

    if kirim:
        X = pd.DataFrame([nilai])[list(meta)]
        prob = float(model.predict_proba(X)[0, 1])
        retur = model.predict(X)[0] == 1
        kelas = 'retur' if retur else 'aman'
        judul = '⚠️ Berpotensi DIRETUR' if retur else '✅ Cenderung TIDAK diretur'
        st.markdown(f"""
<div class="hasil {kelas}">
  <div class="judul">{judul}</div>
  <div class="skor">{prob:.1%}</div>
  <div>Skor model</div>
  <div class="bar"><div style="width:{prob:.1%}"></div></div>
</div>
""", unsafe_allow_html=True)
        st.caption('Skor model dilatih dengan oversampling, sehingga bukan peluang retur yang sebenarnya.')

# ---------- Tab performa ----------
with tab_model:
    st.subheader('Performa pada data uji')
    metrik = list(d['metrik'].items())
    for awal in range(0, len(metrik), 4):
        for kolom, (nama, skor) in zip(st.columns(4), metrik[awal:awal + 4]):
            kolom.metric(str(nama), f'{skor:.3f}')

    st.subheader('Fitur paling berpengaruh')
    penting = pd.Series(d['penting']).sort_values(ascending=False).head(15)
    data = pd.DataFrame({'Fitur': [LABEL.get(f, f) for f in penting.index],
                         'Pengaruh': penting.values})
    grafik = (alt.Chart(data)
              .mark_bar(color='#6366f1', cornerRadiusEnd=4)
              .encode(x=alt.X('Pengaruh:Q', title='Tingkat pengaruh'),
                      y=alt.Y('Fitur:N', sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                      tooltip=['Fitur', alt.Tooltip('Pengaruh:Q', format='.4f')])
              .properties(height=max(200, 30 * len(data))))
    st.altair_chart(grafik, width='stretch')