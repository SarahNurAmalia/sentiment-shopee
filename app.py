from dotenv import load_dotenv
import streamlit as st
import pickle
import re
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import pandas as pd
from datetime import datetime
import google.generativeai as genai
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_KEY")
genai.configure(api_key=GEMINI_API_KEY)

def render_markdown(text):
    """Konversi **bold** dan angka list ke HTML"""
    text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\n(\d+\.)', r'<br>\1', text)
    text = text.replace('\n', '<br>')
    return text

# Page config
st.set_page_config(
    page_title="SentiMeter",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Font Awesome
st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">', unsafe_allow_html=True)

# CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css');
html, body, [class*="css"]{ font-family:'Plus Jakarta Sans',sans-serif; }

/* Background dengan pattern */
.stApp{
    background: #FFF7F5;
    background-image: radial-gradient(circle at 20% 20%, rgba(238,77,45,0.06) 0%, transparent 50%),
                      radial-gradient(circle at 80% 80%, rgba(255,115,55,0.06) 0%, transparent 50%);
}

/* Sidebar bold oranye */
[data-testid="stSidebar"]{
    background: linear-gradient(180deg, #EE4D2D 0%, #C93B18 100%);
    border-right: none;
    box-shadow: 4px 0 20px rgba(238,77,45,0.3);
}
[data-testid="stSidebar"] *{ color: white !important; }
[data-testid="stSidebar"] h3{ color: white !important; font-weight:800 !important; font-size:20px !important; text-shadow: 0 2px 4px rgba(0,0,0,0.15); }
[data-testid="stSidebar"] strong{ color: rgba(255,255,255,0.7) !important; font-size:11px !important; text-transform:uppercase !important; letter-spacing:0.8px !important; }
[data-testid="stSidebar"] p{ color: rgba(255,255,255,0.85) !important; font-size:13.5px !important; line-height:1.6 !important; }
[data-testid="stSidebar"] .stButton > button{
    background: rgba(255,255,255,0.15) !important;
    color: white !important;
    border: 2px solid rgba(255,255,255,0.4) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover{
    background: white !important;
    color: #EE4D2D !important;
    border-color: white !important;
}
[data-testid="stSidebar"] hr{ border-color: rgba(255,255,255,0.2) !important; opacity:1 !important; }
[data-testid="stSidebar"] .stSuccess{ background: rgba(255,255,255,0.15) !important; color: white !important; border: 1px solid rgba(255,255,255,0.3) !important; border-radius: 8px !important; }

            /* Tab styling */
.stTabs [data-baseweb="tab-list"]{
    gap: 8px;
    padding-top: 16px;
    padding-bottom: 4px;
}

.stTabs [data-baseweb="tab"]{
    padding: 10px 24px !important;
    border-radius: 10px 10px 0 0 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

.stTabs [aria-selected="true"]{
    color: #EE4D2D !important;
    font-weight: 800 !important;
}


.page-title{ font-size:32px; font-weight:800; color:#111827; letter-spacing:-0.5px; }
.page-subtitle{ font-size:14px; color:#6B7280; margin-bottom:20px; }

/* Hero banner lebih bold */
.hero-banner{
    background: linear-gradient(135deg, #EE4D2D 0%, #FF7337 50%, #FF9A5C 100%);
    border-radius: 24px;
    padding: 36px 40px;
    margin-bottom: 28px;
    color: white;
    box-shadow: 0 20px 60px rgba(238,77,45,0.35);
    position: relative;
    overflow: hidden;
}
.hero-banner::before{
    content: "";
    position: absolute;
    top: -50px; right: -50px;
    width: 200px; height: 200px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}
.hero-banner::after{
    content: "";
    position: absolute;
    bottom: -80px; left: 30%;
    width: 300px; height: 300px;
    background: rgba(255,255,255,0.05);
    border-radius: 50%;
}
.hero-title{ font-size:26px; font-weight:800; margin-bottom:8px; text-shadow: 0 2px 8px rgba(0,0,0,0.15); position:relative; z-index:1; }
.hero-sub{ font-size:14px; opacity:0.92; line-height:1.7; position:relative; z-index:1; }
.hero-stats{ display:flex; gap:0; margin-top:24px; position:relative; z-index:1; }
.hero-stat{
    text-align:center;
    flex:1;
    padding: 12px 8px;
    border-right: 1px solid rgba(255,255,255,0.2);
}
.hero-stat:last-child{ border-right: none; }
.hero-stat-val{ font-size:26px; font-weight:800; }
.hero-stat-lbl{ font-size:10px; opacity:0.8; text-transform:uppercase; letter-spacing:0.8px; margin-top:2px; }

/* Info cards bold */
.info-row{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin-bottom:28px; }
.info-card{
    background: white;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 8px 25px rgba(238,77,45,0.1);
    border-top: 4px solid #EE4D2D;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    position: relative;
    overflow: hidden;
}
.info-card::before{
    content: "";
    position: absolute;
    top: 0; right: 0;
    width: 60px; height: 60px;
    background: linear-gradient(135deg, rgba(238,77,45,0.08), transparent);
    border-radius: 0 0 0 60px;
}
.info-card:hover{ transform: translateY(-3px); box-shadow: 0 12px 35px rgba(238,77,45,0.15); }
.info-card-title{ font-size:11px; font-weight:700; color:#EE4D2D; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:8px; }
.info-card-val{ font-size:16px; font-weight:800; color:#111827; }
.info-card-sub{ font-size:12px; color:#6B7280; margin-top:4px; line-height:1.5; }

/* Result card bold */
.result-card{
    background: white;
    border-radius: 20px;
    padding: 28px;
    border-left: none;
    border-top: 5px solid #EE4D2D;
    box-shadow: 0 15px 40px rgba(238,77,45,0.15);
    animation: slideIn 0.4s ease;
    position: relative;
    overflow: hidden;
}
.result-card::before{
    content: "";
    position: absolute;
    top: 0; right: 0;
    width: 120px; height: 120px;
    background: linear-gradient(135deg, rgba(238,77,45,0.06), transparent);
    border-radius: 0 0 0 120px;
}
@keyframes slideIn{ from{ opacity:0; transform:translateY(15px); } to{ opacity:1; transform:translateY(0); } }
.result-label{ font-size:11px; font-weight:700; color:#9CA3AF; text-transform:uppercase; letter-spacing:0.8px; }
.result-value{ font-size:36px; font-weight:800; margin-top:6px; letter-spacing:-1px; }
.result-pos{ color:#16A34A; }
.result-neg{ color:#DC2626; }
.result-neu{ color:#F59E0B; }
.confidence-badge{
    display:inline-block;
    margin-top:12px;
    padding:6px 16px;
    border-radius:20px;
    font-size:12px;
    font-weight:700;
    background: linear-gradient(135deg, #FFF1EC, #FFE4D6);
    color:#EE4D2D;
    border: 1px solid rgba(238,77,45,0.2);
}

/* AI cards */
.ai-card{
    background:white;
    border-radius:16px;
    padding:20px 24px;
    box-shadow:0 8px 25px rgba(0,0,0,0.07);
    font-size:14px;
    line-height:1.8;
    color:#374151;
    margin-top:4px;
    animation:slideIn 0.4s ease;
}
.ai-card.orange{ border-left:5px solid #EE4D2D; background: linear-gradient(to right, #FFF7F5, white); }
.ai-card.yellow{ border-left:5px solid #F59E0B; background: linear-gradient(to right, #FFFBF0, white); }
.ai-card.green{ border-left:5px solid #16A34A; background: linear-gradient(to right, #F0FDF4, white); }
.ai-label{ font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:10px; }
.ai-label.orange{ color:#EE4D2D; }
.ai-label.yellow{ color:#D97706; }
.ai-label.green{ color:#16A34A; }

/* Keyword chips */
.keyword-chip{ display:inline-block; padding:6px 14px; margin:3px; border-radius:20px; font-size:12.5px; font-weight:700; }
.chip-negative{ background:linear-gradient(135deg,#FEE2E2,#FECACA); color:#DC2626; box-shadow:0 2px 8px rgba(220,38,38,0.15); }
.chip-positive{ background:linear-gradient(135deg,#DCFCE7,#BBF7D0); color:#16A34A; box-shadow:0 2px 8px rgba(22,163,74,0.15); }
.chip-intensifier{ background:linear-gradient(135deg,#FEF3C7,#FDE68A); color:#D97706; box-shadow:0 2px 8px rgba(217,119,6,0.15); }

/* History */
.history-item{ background:white; border-radius:14px; padding:16px 18px; margin-bottom:10px; border-left:4px solid #E5E7EB; box-shadow:0 4px 12px rgba(0,0,0,.06); transition:transform 0.2s; }
.history-item:hover{ transform:translateX(3px); }
.history-item.pos{ border-left-color:#16A34A; }
.history-item.neg{ border-left-color:#DC2626; }
.history-item.neu{ border-left-color:#F59E0B; }
.history-text{ font-size:13px; color:#374151; margin-bottom:5px; font-weight:500; }
.history-meta{ font-size:11px; color:#9CA3AF; display:flex; justify-content:space-between; }

.example-label{ font-size:11px; font-weight:800; color:#EE4D2D; margin-bottom:10px; text-transform:uppercase; letter-spacing:0.8px; }

/* Metric cards */
.metric-row{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:28px; }
.metric-card{
    background: linear-gradient(135deg, white, #FFF7F5);
    padding:22px;
    border-radius:18px;
    border-top:4px solid #EE4D2D;
    box-shadow:0 8px 25px rgba(238,77,45,0.1);
    transition:.3s;
}
.metric-card:hover{ transform:translateY(-5px); box-shadow:0 15px 35px rgba(238,77,45,0.2); }
.metric-val{ font-size:30px; font-weight:800; color:#EE4D2D; }
.metric-lbl{ color:#6B7280; font-size:13px; margin-top:4px; }

/* Table */
.report-table{ width:100%; border-collapse:collapse; background:white; border-radius:16px; overflow:hidden; box-shadow:0 8px 25px rgba(0,0,0,0.06); }
.report-table th{ background:linear-gradient(135deg,#EE4D2D,#FF7337); color:white; padding:14px; text-align:left; font-weight:700; }
.report-table td{ padding:14px; border-bottom:1px solid #f3f4f6; }
.report-table tr:hover td{ background:#FFF7F5; }

.section-label{ font-size:11px; font-weight:800; color:#EE4D2D; margin-bottom:12px; text-transform:uppercase; letter-spacing:0.8px; }
.step-item{ display:flex; gap:14px; margin-bottom:12px; align-items:flex-start; }
.step-num{ color:white; font-weight:800; background:#EE4D2D; border-radius:8px; width:28px; height:28px; display:flex; align-items:center; justify-content:center; font-size:12px; flex-shrink:0; }
.tech-item{ display:flex; justify-content:space-between; padding:12px 0; border-bottom:1px solid #f1f5f9; }
.tech-key{ color:#64748B; }
.tech-val{ font-weight:700; color:#EE4D2D; }
.divider{ border:none; border-top:1px solid #FFE0D6; margin:20px 0; }

.stButton > button{ background:linear-gradient(135deg,#EE4D2D,#FF7337) !important; color:white !important; border:none !important; border-radius:14px !important; height:50px !important; font-weight:700 !important; font-size:15px !important; transition:all 0.2s ease !important; box-shadow:0 4px 15px rgba(238,77,45,0.3) !important; }
.stButton > button:hover{ background:linear-gradient(135deg,#D94426,#EE4D2D) !important; transform:translateY(-2px) !important; box-shadow:0 8px 25px rgba(238,77,45,0.4) !important; }
button[kind="secondary"]{ background:white !important; color:#EE4D2D !important; border:2px solid #EE4D2D !important; border-radius:20px !important; height:auto !important; padding:8px 16px !important; font-size:12.5px !important; font-weight:700 !important; box-shadow:none !important; }
button[kind="secondary"]:hover{ background:#EE4D2D !important; color:white !important; transform:none !important; box-shadow:0 4px 12px rgba(238,77,45,0.25) !important; }

.stProgress > div > div{ background:linear-gradient(90deg,#EE4D2D,#FF7337); border-radius:10px; }
.stTextArea textarea{ border:2px solid #FFE0D6 !important; border-radius:14px !important; font-size:14px !important; }
.stTextArea textarea:focus{ border-color:#EE4D2D !important; box-shadow:0 0 0 3px rgba(238,77,45,0.1) !important; }

/* Hero badge */
.hero-badge{
    display:inline-block;
    background:rgba(255,255,255,0.2);
    border:1px solid rgba(255,255,255,0.3);
    border-radius:20px;
    padding:5px 14px;
    font-size:11px;
    font-weight:700;
    letter-spacing:0.5px;
    margin-bottom:14px;
    backdrop-filter:blur(10px);
}
.hero-badge i{ margin-right:5px; }
.feature-section-title i{ font-size:10px; }

/* Feature section */
.feature-section-title{
    font-size:13px;
    font-weight:800;
    color:#EE4D2D;
    text-transform:uppercase;
    letter-spacing:1px;
    margin-bottom:16px;
    margin-top:4px;
}
.feature-row{
    display:grid;
    grid-template-columns:repeat(3,1fr);
    gap:14px;
    margin-bottom:28px;
}
.feature-card{
    background:white;
    border-radius:16px;
    padding:20px;
    box-shadow:0 4px 20px rgba(238,77,45,0.08);
    border:1.5px solid #FFE0D6;
    transition:all 0.25s ease;
    animation:fadeUp 0.5s ease both;
}
.feature-card:hover{
    transform:translateY(-4px);
    box-shadow:0 12px 30px rgba(238,77,45,0.15);
    border-color:#EE4D2D;
}
.feature-icon{
    width:44px;
    height:44px;
    background:linear-gradient(135deg,#EE4D2D,#FF7337);
    border-radius:12px;
    display:flex;
    align-items:center;
    justify-content:center;
    margin-bottom:12px;
    box-shadow:0 4px 12px rgba(238,77,45,0.25);
}
.feature-icon i{
    color:white;
    font-size:18px;
}
.feature-name{
    font-size:14px;
    font-weight:800;
    color:#111827;
    margin-bottom:6px;
}
.feature-desc{
    font-size:12.5px;
    color:#6B7280;
    line-height:1.6;
}

/* Animasi */
@keyframes fadeUp{
    from{ opacity:0; transform:translateY(20px); }
    to{ opacity:1; transform:translateY(0); }
}
.feature-card:nth-child(1){ animation-delay:0.05s; }
.feature-card:nth-child(2){ animation-delay:0.1s; }
.feature-card:nth-child(3){ animation-delay:0.15s; }
.feature-card:nth-child(4){ animation-delay:0.2s; }
.feature-card:nth-child(5){ animation-delay:0.25s; }
.feature-card:nth-child(6){ animation-delay:0.3s; }

#MainMenu{ visibility:hidden; }
footer{ visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# Konstanta
NEGATIVE_WORDS = {
    'tidak', 'jangan', 'bukan', 'nggak', 'gak', 'ga', 'jelek', 'buruk',
    'mengecewa', 'kecewa', 'rusak', 'cacat', 'palsu', 'bohong', 'sampah',
    'berantakan', 'kotor', 'lemah', 'lambat', 'mahal', 'sakit', 'mati',
    'hilang', 'pecah', 'bau', 'bising', 'gelap', 'sempit'
}
POSITIVE_WORDS = {
    'bagus', 'mantap', 'puas', 'cepat', 'rapi', 'ramah', 'murah',
    'recommended', 'oke', 'sesuai', 'original', 'aman', 'memuaskan'
}
INTENSIFIER_WORDS = {
    'banget', 'sangat', 'sekali', 'paling', 'amat', 'benar', 'sungguh', 'parah'
}


# Load model
@st.cache_resource
def load_model():
    with open('new_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('new_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

@st.cache_resource
def load_preprocessor():
    factory_stop = StopWordRemoverFactory()
    indo_sw = set(factory_stop.get_stop_words())
    eng_sw = set(stopwords.words('english'))
    all_sw = indo_sw.union(eng_sw)
    factory_stem = StemmerFactory()
    stemmer = factory_stem.create_stemmer()
    return all_sw, stemmer

def preprocess(text, all_sw, stemmer):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    filtered_words = []
    for w in text.split():
        if w not in all_sw or w in NEGATIVE_WORDS or w in INTENSIFIER_WORDS:
            filtered_words.append(w)
    text = ' '.join(filtered_words)
    text = stemmer.stem(text)
    return text


# AI Helper
def ai_jelaskan(teks_asli, sentimen, confidence):
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"""Kamu adalah asisten analisis sentimen ulasan produk Shopee.

Ulasan: "{teks_asli}"
Hasil prediksi: {sentimen} (confidence: {confidence:.0%})

Jelaskan dalam 2-3 kalimat singkat bahasa Indonesia yang santai:
1. Kenapa ulasan ini terdeteksi sebagai {sentimen}
2. Kata atau frasa kunci yang paling mempengaruhi

Jawab langsung tanpa preamble."""
        response = model.generate_content(prompt)
        return render_markdown(response.text)
    except Exception as e:
        return f"Error: {str(e)}"

def ai_saran_produk(teks_asli):
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"""Kamu adalah konsultan produk e-commerce untuk penjual Shopee.

Ulasan negatif dari pembeli: "{teks_asli}"

Berikan 2-3 saran perbaikan yang spesifik dan actionable dalam bahasa Indonesia yang singkat dan praktis.
Format: langsung ke poin sarannya saja, tanpa intro."""
        response = model.generate_content(prompt)
        return render_markdown(response.text)
    except Exception as e:
        return f"Error: {str(e)}"

def ai_insight_riwayat(history):
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        ringkasan = "\n".join([
            f'- "{h["teks"][:60]}" -> {h["sentimen"]} ({h["confidence"]:.0%})'
            for h in history
        ])
        prompt = f"""Kamu adalah analis ulasan produk Shopee.

Riwayat ulasan:
{ringkasan}

Berikan insight singkat dalam bahasa Indonesia (3-4 kalimat):
1. Pola sentimen yang terlihat
2. Hal yang sering dikeluhkan atau dipuji
3. Satu rekomendasi untuk penjual

Jawab langsung tanpa preamble."""
        response = model.generate_content(prompt)
        return render_markdown(response.text)
    except Exception as e:
        return f"Error: {str(e)}"


# Session state
if "history" not in st.session_state:
    st.session_state.history = []


# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 20px 0;">
        <div style="font-size:22px;font-weight:800;color:white;letter-spacing:-0.5px;">SentiMeter</div>
        <div style="font-size:12px;color:rgba(255,255,255,0.7);margin-top:4px;">Analisis Sentimen Ulasan Shopee</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Muat Ulang Cache", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    # Stats sidebar
    st.markdown(f"""
    <div style="margin:8px 0;">
        <div style="font-size:11px;color:rgba(255,255,255,0.6);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:14px;">Sesi Ini</div>
        <div style="background:rgba(255,255,255,0.12);border-radius:12px;padding:14px 16px;margin-bottom:10px;">
            <div style="font-size:24px;font-weight:800;color:white;">{len(st.session_state.history)}</div>
            <div style="font-size:12px;color:rgba(255,255,255,0.7);margin-top:2px;">Ulasan dianalisis</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin:8px 0;">
        <div style="font-size:11px;color:rgba(255,255,255,0.6);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:14px;">Teknologi</div>
        <div style="display:flex;flex-direction:column;gap:8px;">
            <div style="background:rgba(255,255,255,0.12);border-radius:10px;padding:10px 14px;display:flex;align-items:center;gap:10px;">
                <i class="fa-solid fa-brain" style="color:white;font-size:14px;width:18px;"></i>
                <div>
                    <div style="font-size:12px;font-weight:700;color:white;">Machine Learning</div>
                    <div style="font-size:10px;color:rgba(255,255,255,0.6);">Logistic Regression</div>
                </div>
            </div>
            <div style="background:rgba(255,255,255,0.12);border-radius:10px;padding:10px 14px;display:flex;align-items:center;gap:10px;">
                <i class="fa-solid fa-robot" style="color:white;font-size:14px;width:18px;"></i>
                <div>
                    <div style="font-size:12px;font-weight:700;color:white;">Gemini AI</div>
                    <div style="font-size:10px;color:rgba(255,255,255,0.6);">Penjelasan & Saran</div>
                </div>
            </div>
            <div style="background:rgba(255,255,255,0.12);border-radius:10px;padding:10px 14px;display:flex;align-items:center;gap:10px;">
                <i class="fa-solid fa-database" style="color:white;font-size:14px;width:18px;"></i>
                <div>
                    <div style="font-size:12px;font-weight:700;color:white;">146K+ Ulasan</div>
                    <div style="font-size:10px;color:rgba(255,255,255,0.6);">Data training</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# Main content
tab1, tab2, tab3 = st.tabs(["  Analisis  ", "  Performa  ", "  Tentang  "])

# Tab 1: Analisis
with tab1:
    st.markdown('<div class="page-title">Analisis Sentimen</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Masukkan teks ulasan produk untuk mengetahui sentimennya.</div>', unsafe_allow_html=True)

    # Hero banner
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">SentiMeter</div>
        <div class="hero-sub">Deteksi sentimen ulasan produk Shopee secara otomatis menggunakan Machine Learning — didukung penjelasan cerdas dari Gemini AI.</div>
        <div class="hero-stats">
            <div class="hero-stat">
                <div class="hero-stat-val">69.35%</div>
                <div class="hero-stat-lbl">Akurasi Model</div>
            </div>
            <div class="hero-stat">
                <div class="hero-stat-val">146K+</div>
                <div class="hero-stat-lbl">Dataset Ulasan</div>
            </div>
            <div class="hero-stat">
                <div class="hero-stat-val">3</div>
                <div class="hero-stat-lbl">Kelas Sentimen</div>
            </div>
            <div class="hero-stat">
                <div class="hero-stat-val">3</div>
                <div class="hero-stat-lbl">Model ML</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature highlight section
    st.markdown("""
    <div class="feature-section-title"><i class="fa-solid fa-star" style="margin-right:6px;"></i>Fitur Unggulan</div>
    <div class="feature-row">
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-bullseye"></i></div>
            <div class="feature-name">Deteksi Sentimen</div>
            <div class="feature-desc">Klasifikasi ulasan sebagai Positif, Negatif, atau Netral secara otomatis menggunakan Logistic Regression</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-robot"></i></div>
            <div class="feature-name">Penjelasan AI</div>
            <div class="feature-desc">Gemini AI menjelaskan alasan di balik setiap prediksi sentimen dalam bahasa Indonesia yang mudah dipahami</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-lightbulb"></i></div>
            <div class="feature-name">Saran Penjual</div>
            <div class="feature-desc">Khusus ulasan negatif — AI memberikan rekomendasi perbaikan yang actionable untuk penjual Shopee</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-magnifying-glass"></i></div>
            <div class="feature-name">Kata Kunci</div>
            <div class="feature-desc">Highlight kata-kata yang paling mempengaruhi sentimen — positif, negatif, dan intensifier</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-chart-bar"></i></div>
            <div class="feature-name">Probabilitas</div>
            <div class="feature-desc">Tampilkan confidence level model terhadap setiap kelas sentimen secara visual</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"><i class="fa-solid fa-clock-rotate-left"></i></div>
            <div class="feature-name">Riwayat & Insight</div>
            <div class="feature-desc">Simpan riwayat analisis dan dapatkan insight pola sentimen dari AI secara keseluruhan</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Tombol contoh
    st.markdown('<div class="example-label">Coba contoh ulasan</div>', unsafe_allow_html=True)
    ex1, ex2, ex3, ex4 = st.columns(4)
    with ex1:
        if st.button("Positif", use_container_width=True, type="secondary"):
            st.session_state["text_area_input"] = "Barangnya bagus banget, pengiriman cepat dan packaging rapi, recommended seller!"
            st.rerun()
    with ex2:
        if st.button("Negatif", use_container_width=True, type="secondary"):
            st.session_state["text_area_input"] = "Barangnya rusak pas sampai, kecewa banget sama pelayanannya, jangan beli di sini"
            st.rerun()
    with ex3:
        if st.button("Netral", use_container_width=True, type="secondary"):
            st.session_state["text_area_input"] = "Barangnya standar aja, sesuai harga, pengiriman juga biasa biasa saja"
            st.rerun()
    with ex4:
        if st.button("Hapus", use_container_width=True, type="secondary"):
            st.session_state["text_area_input"] = ""
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    user_input = st.text_area(
        "Teks ulasan",
        placeholder="Contoh: Barangnya bagus banget, pengiriman cepat dan packaging rapi...",
        height=130,
        label_visibility="collapsed",
        key="text_area_input"
    )

    col_btn, col_space = st.columns([1, 5])
    with col_btn:
        analyze = st.button("Analisis", type="primary", use_container_width=True)

    if analyze:
        if user_input.strip():
            with st.spinner("Menganalisis..."):
                model, vectorizer = load_model()
                all_sw, stemmer = load_preprocessor()
                clean = preprocess(user_input, all_sw, stemmer)
                vec = vectorizer.transform([clean])
                pred = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0]
                classes = model.classes_
                has_negative = any(word in clean.split() for word in NEGATIVE_WORDS)
                max_prob = max(proba)
                if has_negative and max_prob < 0.45:
                    pred = "negatif"

            st.session_state.history.insert(0, {
                "teks": user_input,
                "sentimen": pred,
                "confidence": float(max_prob),
                "waktu": datetime.now().strftime("%H:%M:%S")
            })
            st.session_state.history = st.session_state.history[:10]

            color_map = {"positif": "result-pos", "negatif": "result-neg", "netral": "result-neu"}
            css_class = color_map.get(pred, "")

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Sentimen Terdeteksi</div>
                <div class="result-value {css_class}">{pred.capitalize()}</div>
                <span class="confidence-badge">Confidence {max_prob:.1%}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Probabilitas</div>', unsafe_allow_html=True)
            for cls, prob in sorted(zip(classes, proba), key=lambda x: -x[1]):
                st.progress(float(prob), text=f"{cls.capitalize()}  {prob:.1%}")

            words_in_clean = clean.split()
            found_negative = [w for w in words_in_clean if w in NEGATIVE_WORDS]
            found_positive = [w for w in words_in_clean if w in POSITIVE_WORDS]
            found_intensifier = [w for w in words_in_clean if w in INTENSIFIER_WORDS]

            if found_negative or found_positive or found_intensifier:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-label">Kata Kunci Terdeteksi</div>', unsafe_allow_html=True)
                chips_html = ""
                for w in found_positive:
                    chips_html += f'<span class="keyword-chip chip-positive">{w}</span>'
                for w in found_negative:
                    chips_html += f'<span class="keyword-chip chip-negative">{w}</span>'
                for w in found_intensifier:
                    chips_html += f'<span class="keyword-chip chip-intensifier">{w}</span>'
                st.markdown(chips_html, unsafe_allow_html=True)

            # Penjelasan AI
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Penjelasan AI</div>', unsafe_allow_html=True)
            with st.spinner("AI menganalisis..."):
                penjelasan = ai_jelaskan(user_input, pred, max_prob)
            if penjelasan:
                st.markdown(f"""
                <div class="ai-card orange">
                    <div class="ai-label orange">Mengapa {pred}?</div>
                    {penjelasan}
                </div>
                """, unsafe_allow_html=True)

            if pred == "negatif":
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-label">Saran Perbaikan untuk Penjual</div>', unsafe_allow_html=True)
                with st.spinner("AI menyusun saran..."):
                    saran = ai_saran_produk(user_input)
                if saran:
                    st.markdown(f"""
                    <div class="ai-card yellow">
                        <div class="ai-label yellow">Rekomendasi Penjual</div>
                        {saran}
                    </div>
                    """, unsafe_allow_html=True)

            with st.expander("Teks setelah preprocessing"):
                st.code(clean, language=None)
        else:
            st.warning("Masukkan teks ulasan terlebih dahulu.")

    # Riwayat
    if st.session_state.history:
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)
        with st.expander(f"Riwayat Analisis ({len(st.session_state.history)})", expanded=False):
            class_map = {"positif": "pos", "negatif": "neg", "netral": "neu"}
            for h in st.session_state.history:
                cls = class_map.get(h["sentimen"], "")
                teks_singkat = h["teks"][:80] + ("..." if len(h["teks"]) > 80 else "")
                st.markdown(f"""
                <div class="history-item {cls}">
                    <div class="history-text">{teks_singkat}</div>
                    <div class="history-meta">
                        <span>{h["sentimen"].capitalize()} • {h["confidence"]:.0%} confidence</span>
                        <span>{h["waktu"]}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            if len(st.session_state.history) >= 3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Analisis Pola dengan AI", type="secondary"):
                    with st.spinner("AI menganalisis pola riwayat..."):
                        insight = ai_insight_riwayat(st.session_state.history)
                    if insight:
                        st.markdown(f"""
                        <div class="ai-card green">
                            <div class="ai-label green">Insight dari Riwayat</div>
                            {insight}
                        </div>
                        """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Hapus Riwayat", type="secondary"):
                st.session_state.history = []
                st.rerun()


# Tab 2: Performa Model
with tab2:
    st.markdown('<div class="page-title">Performa Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Perbandingan algoritma yang diuji pada dataset Shopee Reviews</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="metric-row">
        <div class="metric-card"><div class="metric-val">69.35%</div><div class="metric-lbl">Logistic Regression</div></div>
        <div class="metric-card"><div class="metric-val">68.12%</div><div class="metric-lbl">Naive Bayes</div></div>
        <div class="metric-card"><div class="metric-val">66.77%</div><div class="metric-lbl">SVM</div></div>
        <div class="metric-card"><div class="metric-val">30.000</div><div class="metric-lbl">Total data latih</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Classification Report — Logistic Regression</div>', unsafe_allow_html=True)
    st.markdown("""
    <table class="report-table">
        <thead><tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
        <tbody>
            <tr><td>Negatif</td><td>0.69</td><td>0.79</td><td>0.74</td><td>1000</td></tr>
            <tr><td>Netral</td><td>0.61</td><td>0.57</td><td>0.59</td><td>1000</td></tr>
            <tr><td>Positif</td><td>0.74</td><td>0.68</td><td>0.70</td><td>1000</td></tr>
            <tr><td><strong>Rata-rata</strong></td><td><strong>0.68</strong></td><td><strong>0.68</strong></td><td><strong>0.68</strong></td><td><strong>3000</strong></td></tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)


# Tab 3: Tentang
with tab3:
    st.markdown('<div class="page-title">Tentang SentiMeter</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Platform analisis sentimen ulasan produk berbasis AI</div>', unsafe_allow_html=True)

    # About section
    st.markdown("""
    <div style="background:white;border-radius:20px;padding:32px;box-shadow:0 8px 25px rgba(238,77,45,0.08);margin-bottom:20px;">
        <div style="font-size:18px;font-weight:800;color:#111827;margin-bottom:12px;">Apa itu SentiMeter?</div>
        <div style="font-size:14px;color:#6B7280;line-height:1.9;">
            SentiMeter adalah platform analisis sentimen yang dirancang untuk membantu memahami ulasan produk secara otomatis.
            Dengan menggabungkan kekuatan <strong style="color:#EE4D2D;">Machine Learning</strong> dan
            <strong style="color:#EE4D2D;">Gemini AI</strong>, SentiMeter tidak hanya mendeteksi sentimen —
            tapi juga menjelaskan alasannya dan memberikan rekomendasi yang actionable.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#EE4D2D,#FF7337);border-radius:16px;padding:24px;color:white;text-align:center;">
            <div style="font-size:36px;font-weight:800;">69.35%</div>
            <div style="font-size:13px;opacity:0.9;margin-top:4px;">Akurasi Model</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#EE4D2D,#FF7337);border-radius:16px;padding:24px;color:white;text-align:center;">
            <div style="font-size:36px;font-weight:800;">146K+</div>
            <div style="font-size:13px;opacity:0.9;margin-top:4px;">Data Ulasan</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#EE4D2D,#FF7337);border-radius:16px;padding:24px;color:white;text-align:center;">
            <div style="font-size:36px;font-weight:800;">3</div>
            <div style="font-size:13px;opacity:0.9;margin-top:4px;">Kelas Sentimen</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-label">Cara Kerja</div>', unsafe_allow_html=True)
        steps = [
            ("Input", "Masukkan teks ulasan produk Shopee"),
            ("Preprocessing", "Teks dibersihkan & diproses dengan PySastrawi"),
            ("Vektorisasi", "Teks diubah ke angka dengan TF-IDF"),
            ("Prediksi", "Model ML menentukan sentimen"),
            ("AI Explain", "Gemini AI menjelaskan hasil & memberi saran"),
        ]
        steps_html = "".join([f'<div class="step-item"><span class="step-num">{i}</span><div><strong>{t}</strong><br><span style="font-size:12px;color:#6B7280;">{d}</span></div></div>' for i, (t,d) in enumerate(steps, 1)])
        st.markdown(steps_html, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-label">Teknologi</div>', unsafe_allow_html=True)
        techs = {
            "Machine Learning": "scikit-learn",
            "NLP Indonesia": "PySastrawi",
            "AI Generatif": "Gemini 2.5 Flash",
            "Web Framework": "Streamlit",
            "Bahasa": "Python 3.12",
        }
        techs_html = "".join([f'<div class="tech-item"><span class="tech-key">{k}</span><span class="tech-val">{v}</span></div>' for k, v in techs.items()])
        st.markdown(techs_html, unsafe_allow_html=True)