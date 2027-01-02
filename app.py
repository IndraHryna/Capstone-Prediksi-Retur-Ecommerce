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
.hasil {border-radius: 12px; padding: 16px 20px; border: 1px solid; text-align: center;}
.hasil.retur {background: rgba(239,68,68,.10); border-color: rgba(239,68,68,.45);}
.hasil.aman {background: rgba(34,197,94,.10); border-color: rgba(34,197,94,.45);}
.hasil .judul {font-size: 1.35rem; font-weight: 700;}
.hasil .ket {margin-top: 4px; opacity: .8;}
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
        # ---------- Indikator ----------
        # Level mengikuti keputusan model; batas 35% hanya untuk tampilan.
        level = 'Tinggi' if retur else ('Sedang' if prob >= 0.35 else 'Rendah')
        saran = ('Pesanan ini perlu diperiksa lebih lanjut.' if retur
                 else 'Model tidak menandai pesanan ini sebagai retur.')
        st.write('')
        bingkai = st.container(border=True)
        bingkai.markdown(f"""
<div class="hasil {kelas}">
  <div class="judul">{judul}</div>
  <div class="ket">{saran}</div>
</div>
""", unsafe_allow_html=True)

        # Donat berindikator: cincin luar = zona risiko, cincin dalam = skor.
        warna = {'Rendah': '#22c55e', 'Sedang': '#f59e0b', 'Tinggi': '#ef4444'}[level]
        skala = alt.Scale(domain=[0, 1])
        zona = pd.DataFrame({'Zona': ['Rendah', 'Sedang', 'Tinggi'],
                             'Awal': [0.0, 0.35, 0.5], 'Akhir': [0.35, 0.5, 1.0]})
        cincin_zona = (alt.Chart(zona).mark_arc(innerRadius=108, outerRadius=122)
                       .encode(theta=alt.Theta('Awal:Q', scale=skala, stack=None), theta2='Akhir:Q',
                               color=alt.Color('Zona:N', legend=None,
                                               scale=alt.Scale(domain=['Rendah', 'Sedang', 'Tinggi'],
                                                               range=['#22c55e', '#f59e0b', '#ef4444'])),
                               tooltip=['Zona']))

        def busur(awal, akhir, isi, dalam, luar):
            return (alt.Chart(pd.DataFrame({'a': [awal], 'b': [akhir]}))
                    .mark_arc(innerRadius=dalam, outerRadius=luar, color=isi)
                    .encode(theta=alt.Theta('a:Q', scale=skala, stack=None), theta2='b:Q'))

        def tulisan(teks, dy, ukuran, isi):
            return (alt.Chart(pd.DataFrame({'t': [teks]}))
                    .mark_text(dy=dy, fontSize=ukuran, fontWeight='bold', color=isi)
                    .encode(text='t:N'))

        grafik_donat = alt.layer(
            cincin_zona,
            busur(0, 1, '#cbd5e1', 72, 102),                                          # latar
            busur(0, prob, warna, 72, 102),                                           # skor
            busur(max(prob - 0.006, 0), min(prob + 0.006, 1), '#64748b', 66, 128),    # penunjuk
            tulisan(f'{prob:.1%}', -10, 28, warna),
            tulisan(f'Risiko {level}', 20, 15, warna),
        ).properties(height=320, padding={'top': 8, 'bottom': 8})
        bingkai.altair_chart(grafik_donat, width='stretch')
        bingkai.markdown('<div style="text-align:center;font-size:.9rem">'
                         '<span style="color:#22c55e">●</span> Rendah &nbsp;&nbsp;'
                         '<span style="color:#f59e0b">●</span> Sedang &nbsp;&nbsp;'
                         '<span style="color:#ef4444">●</span> Tinggi</div>', unsafe_allow_html=True)
        bingkai.caption('Skor model dilatih dengan oversampling, sehingga bukan peluang retur yang sebenarnya.')

        st.write('')
        with st.expander('📈 Lihat analisis tambahan'):
            # ---------- Grafik tambahan ----------
            g_banding, g_simulasi = st.tabs(['Perbandingan skor', 'Simulasi perubahan'])

            angka_fitur = [c for c in meta if meta[c][0] != 'cat'
                           and c not in ('order_month', 'order_dayofweek', 'has_certification')]

            with g_banding:
                banding = pd.DataFrame({'Kelas': ['Diretur', 'Tidak diretur'], 'Skor': [prob, 1 - prob]})
                batang = (alt.Chart(banding)
                          .encode(x=alt.X('Skor:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                                  y=alt.Y('Kelas:N', sort=None, title=None)))
                isi = batang.mark_bar(cornerRadiusEnd=5).encode(
                    color=alt.Color('Kelas:N', legend=None,
                                    scale=alt.Scale(domain=['Diretur', 'Tidak diretur'],
                                                    range=['#ef4444', '#22c55e'])))
                st.altair_chart(isi.properties(height=160), width='stretch')

            with g_simulasi:
                urutan = sorted(angka_fitur, key=lambda c: d['penting'].get(c, 0), reverse=True)[:4]
                kolom_sim = st.columns(2, gap='large')
                for i, c in enumerate(urutan):
                    _, lo, med, hi, bulat = meta[c]
                    titik = np.linspace(lo, hi, 25)
                    if bulat:
                        titik = np.unique(titik.round().astype(int))
                    coba = pd.DataFrame([nilai] * len(titik))[list(meta)]
                    coba[c] = titik
                    hasil = pd.DataFrame({'x': titik, 'Skor': model.predict_proba(coba)[:, 1]})
                    garis = alt.Chart(hasil).mark_line(color='#6366f1', point=True).encode(
                        x=alt.X('x:Q', title=LABEL.get(c, c), scale=alt.Scale(zero=False)),
                        y=alt.Y('Skor:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')))
                    posisi = alt.Chart(pd.DataFrame({'x': [nilai[c]]})).mark_rule(
                        color='#f59e0b', strokeDash=[6, 4], strokeWidth=2).encode(x='x:Q')
                    kolom_sim[i % 2].altair_chart((garis + posisi).properties(height=220), width='stretch')
                st.caption('Skor jika satu isian diubah dan isian lain tetap. Garis jingga: isianmu saat ini. '
                           'Ini perilaku model, bukan hubungan sebab-akibat.')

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