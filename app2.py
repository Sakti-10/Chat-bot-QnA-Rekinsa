import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from datetime import datetime
import time
from difflib import SequenceMatcher

# Pastikan Sastrawi terinstall: pip install Sastrawi
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    SASTRAWI_AVAILABLE = True
except ImportError:
    SASTRAWI_AVAILABLE = False

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="REKINSA Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CUSTOM CSS =====
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Hide Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display:none;}
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: #000000;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #09090b;
        border-right: 1px solid #27272a;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding: 1.5rem 1rem;
    }
    
    /* Sidebar Header */
    .sidebar-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid #27272a;
    }
    
    .sidebar-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #a78bfa;
        margin: 0;
    }
    
    /* History Items */
    .history-item {
        background: #18181b;
        border: 1px solid #27272a;
        border-radius: 10px;
        padding: 0.875rem;
        margin-bottom: 0.75rem;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    
    .history-item:hover {
        background: #27272a;
        border-color: #8b5cf6;
        transform: translateX(2px);
    }
    
    .history-question {
        font-size: 0.9rem;
        color: #e4e4e7;
        font-weight: 500;
        margin-bottom: 0.5rem;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    
    .history-time {
        font-size: 0.75rem;
        color: #71717a;
    }
    
    .history-empty {
        text-align: center;
        color: #71717a;
        font-size: 0.9rem;
        padding: 2rem 1rem;
    }
    
    /* Main Container */
    .main {
        background: #000000;
        padding: 0;
    }
    
    .block-container {
        padding: 2rem 1rem;
        max-width: 1200px;
    }
    
    /* Header */
    .app-header {
        text-align: center;
        margin-bottom: 2rem;
        padding: 1.5rem;
        background: rgba(139, 92, 246, 0.05);
        border: 1px solid rgba(139, 92, 246, 0.1);
        border-radius: 16px;
    }
    
    .app-title {
        font-size: 2rem;
        font-weight: 700;
        color: #a78bfa;
        margin: 0 0 0.5rem 0;
    }
    
    .app-subtitle {
        font-size: 0.9rem;
        color: #71717a;
        margin: 0;
        font-weight: 400;
    }
    
    /* Chat Container */
    .chat-wrapper {
        background: #09090b;
        border: 1px solid #27272a;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        min-height: 450px;
        max-height: 550px;
        overflow-y: auto;
        display: flex;
        flex-direction: column;
    }
    
    /* Auto scroll to bottom */
    .chat-messages {
        display: flex;
        flex-direction: column;
        gap: 1rem;
    }
    
    /* Messages */
    .message {
        animation: slideIn 0.3s ease-out;
        display: flex;
        align-items: flex-end;
        gap: 0.5rem;
    }
    
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .message-user {
        justify-content: flex-end;
        margin-left: auto;
    }
    
    .message-assistant {
        justify-content: flex-start;
        margin-right: auto;
    }
    
    .message-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        flex-shrink: 0;
    }
    
    .avatar-user {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
    }
    
    .avatar-assistant {
        background: #27272a;
        border: 1px solid #3f3f46;
    }
    
    .message-bubble {
        max-width: 70%;
        padding: 0.875rem 1.125rem;
        border-radius: 16px;
        word-wrap: break-word;
        position: relative;
    }
    
    .bubble-user {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
        color: #ffffff;
        border-bottom-right-radius: 4px;
    }
    
    .bubble-assistant {
        background: #18181b;
        color: #e4e4e7;
        border: 1px solid #27272a;
        border-bottom-left-radius: 4px;
    }
    
    .message-content {
        font-size: 0.95rem;
        line-height: 1.6;
        margin: 0;
    }
    
    .message-time {
        font-size: 0.7rem;
        color: #71717a;
        margin-top: 0.25rem;
        text-align: right;
    }
    
    .bubble-user .message-time {
        color: rgba(255, 255, 255, 0.7);
    }
    
    .welcome-message {
        text-align: center;
        color: #71717a;
        padding: 2rem;
        margin: auto;
    }
    
    .welcome-message h3 {
        color: #a78bfa;
        font-size: 1.5rem;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    
    .welcome-message p {
        font-size: 0.95rem;
        line-height: 1.8;
        margin: 0.5rem 0;
    }
    
    /* Input Container */
    .input-wrapper {
        background: #09090b;
        border: 1px solid #27272a;
        border-radius: 16px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    /* Streamlit Input Overrides */
    .stTextInput > div > div > input {
        background: #18181b !important;
        border: 1px solid #3f3f46 !important;
        color: #e4e4e7 !important;
        border-radius: 12px !important;
        padding: 0.875rem 1rem !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #8b5cf6 !important;
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.1) !important;
        outline: none !important;
    }
    
    .stTextInput > div > div > input::placeholder {
        color: #52525b !important;
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.875rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
        width: 100%;
        height: auto;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(139, 92, 246, 0.3) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* Sample Questions */
    .samples-wrapper {
        margin-top: 1rem;
    }
    
    .samples-title {
        font-size: 0.85rem;
        color: #71717a;
        margin-bottom: 0.75rem;
        text-align: center;
        font-weight: 500;
    }
    
    .sample-button {
        background: #18181b !important;
        border: 1px solid #27272a !important;
        color: #a1a1aa !important;
        border-radius: 10px !important;
        padding: 0.625rem 1rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }
    
    .sample-button:hover {
        background: #27272a !important;
        border-color: #8b5cf6 !important;
        color: #e4e4e7 !important;
        transform: translateY(-1px);
    }
    
    /* Scrollbar */
    .chat-wrapper::-webkit-scrollbar {
        width: 6px;
    }
    
    .chat-wrapper::-webkit-scrollbar-track {
        background: transparent;
    }
    
    .chat-wrapper::-webkit-scrollbar-thumb {
        background: #27272a;
        border-radius: 3px;
    }
    
    .chat-wrapper::-webkit-scrollbar-thumb:hover {
        background: #3f3f46;
    }
    
    /* Form Styling */
    [data-testid="stForm"] {
        border: none !important;
        padding: 0 !important;
        background: transparent !important;
    }
    
    /* Remove default spacing */
    .element-container {
        margin: 0 !important;
    }
    
    div[data-testid="column"] {
        padding: 0 0.25rem !important;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #8b5cf6 !important;
    }
    
    /* Info/Warning boxes */
    .stAlert {
        background: #18181b;
        border: 1px solid #27272a;
        border-radius: 12px;
        color: #e4e4e7;
    }
    
    /* Sidebar Buttons */
    [data-testid="stSidebar"] .stButton > button {
        background: #18181b !important;
        border: 1px solid #27272a !important;
        color: #e4e4e7 !important;
        border-radius: 10px !important;
        padding: 0.75rem 1rem !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        width: 100%;
        margin-bottom: 0.5rem;
    }
    
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #27272a !important;
        border-color: #8b5cf6 !important;
        transform: translateY(-1px);
    }
    
    /* New Chat Button */
    .new-chat-btn {
        background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%) !important;
        border: none !important;
        color: white !important;
    }
    
    .new-chat-btn:hover {
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.3) !important;
    }
    
    /* Footer */
    .footer {
        margin-top: 3rem;
        padding: 2rem 1rem;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.05) 0%, rgba(124, 58, 237, 0.05) 100%);
        border: 1px solid rgba(139, 92, 246, 0.1);
        border-radius: 16px;
        text-align: center;
    }
    
    .footer-content {
        max-width: 500px;
        margin: 0 auto;
    }
    
    .footer-title {
        font-size: 0.85rem;
        color: #71717a;
        font-weight: 600;
        margin-bottom: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .footer-name {
        font-size: 1.25rem;
        color: #a78bfa;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .footer-info {
        font-size: 0.95rem;
        color: #a1a1aa;
        margin: 0.25rem 0;
        font-weight: 500;
    }
    
    .footer-university {
        font-size: 0.9rem;
        color: #71717a;
        margin: 0.25rem 0;
    }
    
    .footer-year {
        font-size: 0.8rem;
        color: #52525b;
        margin-top: 0.75rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ===== SYNONYM MAPPING LENGKAP (Updated + Pronouns) =====
SYNONYM_MAP = {
    # 1. Variasi Nama Prodi & Kampus
    'rekinsa': 'rekayasa instrumentasi dan automasi',
    'ria': 'rekayasa instrumentasi dan automasi',
    'ia': 'rekayasa instrumentasi dan automasi',
    'prodi ia': 'rekayasa instrumentasi dan automasi',
    'jurusan ia': 'rekayasa instrumentasi dan automasi',
    'teknik instrumentasi': 'rekayasa instrumentasi',
    'itera': 'institut teknologi sumatera',
    'kampus': 'institut teknologi sumatera',

    # 2. Istilah Teknis & Software
    'otomasi': 'automasi',
    'automation': 'automasi',
    'automatic': 'otomatis',
    'control': 'kendali',
    'kontrol': 'kendali',
    'actuator': 'aktuator',
    'sensors': 'sensor',
    'sensing': 'sensor',
    'iot': 'internet of things',
    'ai': 'kecerdasan buatan',
    'plc': 'programmable logic controller',
    'vscode': 'visual studio code',
    'vs code': 'visual studio code',
    'eagle': 'eagle pcb',
    'altium': 'altium designer',
    'thonny': 'thonny ide',
    'simulink': 'matlab',
    'proteus': 'proteus isis',
    'fritzing': 'fritzing',
    
    # 3. Istilah Akademik
    'ta': 'tugas akhir',
    'skripsi': 'tugas akhir',
    'kp': 'kerja praktik',
    'magang': 'kerja praktik',
    'hima': 'himpunan mahasiswa',
    'himaria': 'himpunan mahasiswa',
    'maba': 'mahasiswa baru',
    'kating': 'kakak tingkat',
    'danus': 'dana usaha',
    'sp': 'semester pendek',
    'do': 'drop out',
    'nasakom': 'nasib satu koma',
    'ip': 'indeks prestasi',
    'ukt': 'uang kuliah tunggal',
    'bebas pustaka': 'bebas pustaka',
    'yudisium': 'yudisium',
    'wisuda': 'wisuda',
    'cuti': 'cuti akademik',
    'prak': 'praktikum',
    'laprak': 'laporan praktikum',

    # 4. Lokasi & Fasilitas
    'kos': 'kost',
    'kosan': 'kost',
    'asrama': 'asrama itera',
    'tb': 'asrama',
    'bkl': 'kantin bkl',
    'kantin': 'kantin',
    'poli': 'poliklinik',
    'klinik': 'poliklinik',
    'masjid': 'masjid raya at tanwir',
    'gku': 'gedung kuliah umum',
    'labtek': 'laboratorium teknik',
    'embung': 'embung',

    # 5. Kata Tanya & Umum
    'ga': 'tidak',
    'gak': 'tidak',
    'nggak': 'tidak',
    'tak': 'tidak',
    'knp': 'mengapa',
    'napa': 'mengapa',
    'kenapa': 'mengapa',
    'gimana': 'bagaimana',
    'kek mana': 'bagaimana',
    'kapan': 'kapan',
    'kpn': 'kapan',
    'apa': 'apa',
    'siapa': 'siapa',
    'sapa': 'siapa',
    'bikin': 'buat',
    'guna': 'fungsi',
    'kegunaan': 'fungsi',
    'brp': 'berapa',
    'dmn': 'dimana',
    'lokasi': 'alamat',

    # 6. Kata Ganti (Pronouns) - BARU DITAMBAHKAN
    'gw': 'saya',
    'gue': 'saya',
    'gua': 'saya',
    'w': 'saya',
    'aku': 'saya',
    'lu': 'kamu',
    'lo': 'kamu',
    'elu': 'kamu',
    'lw': 'kamu',
    'u': 'kamu',
    'min': 'admin',     # Sering dipanggil mimin/admin
    'bang': 'kakak',
    'kak': 'kakak',
    'mas': 'kakak',
    'mbak': 'kakak',

    # 7. Chit-Chat
    'hi': 'halo',
    'hello': 'halo',
    'hai': 'halo',
    'pagi': 'selamat pagi',
    'siang': 'selamat siang',
    'sore': 'selamat sore',
    'malam': 'selamat malam',
    'assalamualaikum': 'assalamualaikum',
    'makasih': 'terima kasih',
    'thanks': 'terima kasih',
    'kabar': 'apa kabar',

    # 8. Profil Pembuat
    'ig': 'instagram',
    'insta': 'instagram',
    'sosmed': 'media sosial',
    'akun': 'media sosial',
    'author': 'pembuat',
    'creator': 'pembuat',
    'dev': 'pembuat',
    'founder': 'pembuat',
    'sakti': 'hadiyan sakti kertowinangun',
    'hadiyan': 'hadiyan sakti kertowinangun',
    'cewek': 'pacar',
    'cowok': 'pacar',
    'pasangan': 'pacar',
    'jomblo': 'status'
}

# ===== PREPROCESSING FUNCTIONS (VERSI BENAR) =====

# 1. Fungsi Hapus Tanda Baca (INI YANG KURANG TADI)
def clean_punctuation(text):
    # Mengganti semua karakter selain huruf/angka dengan spasi
    # Contoh: "ria?" menjadi "ria "
    return re.sub(r'[^\w\s]', ' ', text)

def case_folding(text):
    return text.lower()

def apply_synonyms(text):
    words = text.split()
    result = []
    i = 0
    while i < len(words):
        # Cek frasa 5 kata
        if i + 4 < len(words):
            phrase5 = ' '.join(words[i:i+5])
            if phrase5 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase5])
                i += 5
                continue
        # Cek frasa 4 kata
        if i + 3 < len(words):
            phrase4 = ' '.join(words[i:i+4])
            if phrase4 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase4])
                i += 4
                continue
        # Cek frasa 3 kata
        if i + 2 < len(words):
            phrase3 = ' '.join(words[i:i+3])
            if phrase3 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase3])
                i += 3
                continue
        # Cek frasa 2 kata
        if i + 1 < len(words):
            phrase2 = ' '.join(words[i:i+2])
            if phrase2 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase2])
                i += 2
                continue
        # Cek 1 kata
        word = words[i]
        if word in SYNONYM_MAP:
            result.append(SYNONYM_MAP[word])
        else:
            result.append(word)
        i += 1
    return ' '.join(result)

def get_similarity_ratio(word1, word2):
    return SequenceMatcher(None, word1, word2).ratio()

def correct_typo(text, vocabulary, threshold=0.75):
    """
    Versi FINAL: Mengoreksi typo DAN langsung menerjemahkan sinonimnya.
    """
    words = text.split()
    corrected_words = []
    
    # 1. Setup Vocabulary Lengkap
    important_terms = {
        'ia', 'ria', 'ta', 'kp', 'sks', 'plc', 'iot', 'pid', 'hmi', 'dcs',
        'scada', 'itera', 'fti', 'gku', 'lab', 'led', 'lcd'
    }
    # Kita butuh kunci sinonim (rekinsa, hima, dll) agar bisa dijadikan target koreksi
    synonym_keys = set(SYNONYM_MAP.keys())
    full_vocab = vocabulary.union(important_terms).union(synonym_keys)

    for word in words:
        # Cek apakah kata valid?
        if word in full_vocab:
            # Jika kata valid ternyata ada di kamus sinonim, terjemahkan juga!
            # (Misal: user ketik 'rekinsa' dengan benar, pastikan jadi 'rekayasa...')
            if word in SYNONYM_MAP:
                corrected_words.append(SYNONYM_MAP[word])
            else:
                corrected_words.append(word)
            continue
            
        # Jangan koreksi kata terlalu pendek
        if len(word) < 3: 
            corrected_words.append(word)
            continue

        # Cari kata paling mirip
        best_match = word
        best_score = 0
        
        for vocab_word in full_vocab:
            if abs(len(word) - len(vocab_word)) > 2:
                continue
            score = SequenceMatcher(None, word, vocab_word).ratio()
            if score > best_score:
                best_score = score
                best_match = vocab_word
        
        # Cek Threshold (0.75 sudah pas untuk rekinsuy -> rekinsa)
        if best_score >= threshold:
            # === BAGIAN PENTING ===
            # Jika hasil koreksi (misal: 'rekinsa') ada di kamus sinonim,
            # JANGAN kembalikan 'rekinsa', tapi kembalikan ARTINYA.
            if best_match in SYNONYM_MAP:
                corrected_words.append(SYNONYM_MAP[best_match])
            else:
                corrected_words.append(best_match)
        else:
            corrected_words.append(word)
            
    return ' '.join(corrected_words)


def tokenizing(text):

    # \w+ artinya: Ambil kata (a-z, 0-9)
    return re.findall(r'\w+', text)
    """
    Tokenisasi menggunakan Regex (Regular Expression).
    Mengambil semua karakter alfanumerik (huruf & angka) dan membuang simbol.
    """
    


# ===== PREPROCESSING PIPELINE (VERSI FIX) =====
def preprocess_text(text, stopword_remover=None, stemmer=None):
    # 1. Lowercase
    text = case_folding(text)
    
    # 2. Tokenisasi Canggih (Pakai Regex)
    # Ini otomatis memecah kalimat jadi list kata DAN membuang tanda baca
    tokens = tokenizing(text)
    
    # Gabung lagi jadi string untuk diproses synonym/typo
    # (Karena fungsi synonym kita butuh input string)
    text_clean = ' '.join(tokens)
    
    # 3. Ganti Sinonim & Typo
    text_clean = apply_synonyms(text_clean)
    
    # 4. Stopword & Stemming
    if stopword_remover:
        text_clean = stopword_remover.remove(text_clean)
    if stemmer:
        text_clean = stemmer.stem(text_clean)
        
    return text_clean

# ===== INITIALIZE SESSION STATE =====
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None
if 'chat_sessions' not in st.session_state:
    st.session_state.chat_sessions = []
if 'current_session_id' not in st.session_state:
    st.session_state.current_session_id = None

# ===== QA SYSTEM CLASS =====
class QASystem:
    def __init__(self, df):
        self.df = df
        # Improved TF-IDF with bigrams
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        
        if SASTRAWI_AVAILABLE:
            factory = StemmerFactory()
            self.stemmer = factory.create_stemmer()
            stop_factory = StopWordRemoverFactory()
            self.stopword_remover = stop_factory.create_stop_word_remover()
        else:
            self.stemmer = None
            self.stopword_remover = None
        
        # Clean data first
        self.df['pertanyaan'] = self.df['pertanyaan'].str.strip()
        self.df['jawaban'] = self.df['jawaban'].str.strip()
        
        # Preprocessing
        self.df['pertanyaan_clean'] = self.df['pertanyaan'].apply(
            lambda x: preprocess_text(x, self.stopword_remover, self.stemmer)
        )
        
        all_words = ' '.join(self.df['pertanyaan_clean']).split()
        self.vocabulary = set(all_words)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['pertanyaan_clean'])
    
    def answer_question(self, question, threshold=0.25):
        # 1. Preprocessing Input User
        question_clean = preprocess_text(question, self.stopword_remover, self.stemmer)
        question_corrected = correct_typo(question_clean, self.vocabulary)
        
        # 2. Hitung Vektor
        question_vector = self.vectorizer.transform([question_corrected])
        similarities = cosine_similarity(question_vector, self.tfidf_matrix)[0]
        
        # 3. Ambil Skor Tertinggi
        top_indices = np.argsort(similarities)[-5:][::-1]
        best_idx = top_indices[0]
        best_score = similarities[best_idx]
        
        # === FITUR DEBUGGING (LIHAT DI TERMINAL) ===
        print("\n" + "="*30)
        print(f"📥 INPUT USER ASLI: {question}")
        print(f"🧹 SETELAH DIBERSIHKAN: {question_clean}")
        print(f"✨ SETELAH TYPO FIX: {question_corrected}")
        print(f"📊 SKOR KEMIRIPAN: {best_score}")
        print(f"🎯 MATCH DENGAN SOAL: {self.df.iloc[best_idx]['pertanyaan']}")
        print(f"🤖 JAWABAN BOT: {self.df.iloc[best_idx]['jawaban'][:50]}...")
        print("="*30 + "\n")
        # ===========================================
        
        if best_score >= threshold:
            return {
                'jawaban': self.df.iloc[best_idx]['jawaban'],
                'score': best_score,
                'found': True
            }
        else:
            return {
                'jawaban': "Maaf, saya tidak menemukan jawaban yang relevan. Coba gunakan kata kunci lain.",
                'score': best_score,
                'found': False
            }

# ===== LOAD DATA =====
@st.cache_resource
def load_data():
    try:
        # Try multiple encodings
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'iso-8859-1']
        df = None
        
        for encoding in encodings:
            try:
                df = pd.read_csv('dataset_qna.csv', encoding=encoding)
                print(f"✓ Dataset loaded with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        
        if df is None:
            df = pd.read_csv('dataset_qna.csv')
        
        # Validate data
        required_columns = ['pertanyaan', 'jawaban']
        if not all(col in df.columns for col in required_columns):
            st.error(f"❌ CSV harus memiliki kolom: {required_columns}")
            return None
        
        # Remove duplicates and empty rows
        df = df.dropna(subset=['pertanyaan', 'jawaban'])
        df = df.drop_duplicates(subset=['pertanyaan'])
        
        print(f"✓ Dataset loaded: {len(df)} entries")
        print(f"✓ Columns: {list(df.columns)}")
        
        return df
    except FileNotFoundError:
        st.error("❌ File 'dataset_qna.csv' tidak ditemukan!")
        return None
    except Exception as e:
        st.error(f"❌ Error loading dataset: {e}")
        return None

@st.cache_resource
def initialize_qa_system(df):
    return QASystem(df)

# ===== MAIN APP =====
def main():
    # Sidebar - History
    with st.sidebar:
        st.markdown('<div class="sidebar-header"><h2 class="sidebar-title">💬 Riwayat Chat</h2></div>', unsafe_allow_html=True)
        
        # New Chat Button
        if st.button("➕ Chat Baru", key="new_chat", use_container_width=True):
            # Save current session if has messages
            if st.session_state.chat_history:
                session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                first_question = st.session_state.chat_history[0]['question'][:50]
                st.session_state.chat_sessions.append({
                    'id': session_id,
                    'title': first_question,
                    'timestamp': datetime.now().strftime("%d/%m/%Y %H:%M"),
                    'messages': st.session_state.chat_history.copy()
                })
            
            # Start new chat
            st.session_state.chat_history = []
            st.session_state.current_session_id = None
            st.rerun()
        
        # Clear All History Button
        if st.button("🗑️ Hapus Semua Riwayat", key="clear_all"):
            st.session_state.chat_sessions = []
            st.session_state.chat_history = []
            st.session_state.current_session_id = None
            st.rerun()
        
        st.markdown("---")
        
        # Display chat sessions
        if st.session_state.chat_sessions:
            for session in reversed(st.session_state.chat_sessions):
                with st.container():
                    if st.button(
                        f"💬 {session['title']}\n🕒 {session['timestamp']}",
                        key=f"session_{session['id']}",
                        use_container_width=True
                    ):
                        # Load this session
                        st.session_state.chat_history = session['messages'].copy()
                        st.session_state.current_session_id = session['id']
                        st.rerun()
        else:
            st.markdown('<div class="history-empty">Belum ada riwayat chat<br>Mulai percakapan baru! 💭</div>', unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="app-header">
        <h1 class="app-title">🤖 REKINSA Assistant</h1>
        <p class="app-subtitle">Asisten Cerdas untuk Rekayasa Instrumentasi dan Automasi</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load dataset
    df = load_data()
    
    if df is None:
        st.error("Dataset tidak ditemukan. Pastikan file 'dataset_qna.csv' tersedia.")
        return
    
    # Initialize QA System
    if st.session_state.qa_system is None:
        with st.spinner("Memuat sistem..."):
            try:
                st.session_state.qa_system = initialize_qa_system(df)
                time.sleep(0.3)
                st.success(f"✅ Sistem siap! Dataset: {len(df)} Q&A")
            except Exception as e:
                st.error(f"❌ Error inisialisasi: {e}")
                return
    
    # Chat Container
  
    
    if len(st.session_state.chat_history) == 0:
        st.markdown("""
        <div class="welcome-message">
            <h3>👋 Selamat Datang!</h3>
            <p>Saya siap membantu menjawab pertanyaan tentang:</p>
            <p>🎓 Program Studi RIA • 🤖 Teknologi Automasi • 📚 Informasi Kampus</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for chat in st.session_state.chat_history:
            # User message
            st.markdown(f"""
            <div class="message message-user">
                <div class="message-bubble bubble-user">
                    <p class="message-content">{chat['question']}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Assistant message
            st.markdown(f"""
            <div class="message message-assistant">
                <div class="message-bubble bubble-assistant">
                    <p class="message-content">{chat['answer']}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Input Area
    
    with st.form(key='question_form', clear_on_submit=True):
        col1, col2 = st.columns([6, 1])
        
        with col1:
            user_question = st.text_input(
                "question",
                placeholder="Ketik pertanyaan Anda di sini...",
                label_visibility="collapsed"
            )
        
        with col2:
            submit = st.form_submit_button("Kirim")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Process question
    if submit and user_question.strip():
        with st.spinner("Berpikir..."):
            try:
                result = st.session_state.qa_system.answer_question(user_question, threshold=0.25)
                
                # Check if answer quality is poor
                if result['found'] and result['score'] < 0.4:
                    # Show warning in console but still show answer
                    print(f"⚠️ Low confidence answer: {result['score']:.2%}")
                
                st.session_state.chat_history.append({
                    'question': user_question,
                    'answer': result['jawaban']
                })
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error: {e}")
                print(f"Error details: {e}")
    
    # Sample Questions
    st.markdown('<div class="samples-wrapper">', unsafe_allow_html=True)
    st.markdown('<p class="samples-title">💡 Contoh Pertanyaan</p>', unsafe_allow_html=True)
    
    samples = [
        "Apa itu sensor?",
        "Apa itu Rekinsa?",
        "visi Prodi RIA",
        "Koordinator Program Studi IA",
        "Siapa pembuat kamu?"
    ]
    
    cols = st.columns(5)
    for idx, (col, sample) in enumerate(zip(cols, samples)):
        with col:
            if st.button(sample, key=f"sample_{idx}"):
                result = st.session_state.qa_system.answer_question(sample, threshold=0.25)
                st.session_state.chat_history.append({
                    'question': sample,
                    'answer': result['jawaban']
                })
                st.rerun()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <div class="footer-content">
            <p class="footer-title">👨‍💻 Developer</p>
            <p class="footer-name">Hadiyan Sakti Kertowinangun</p>
            <p class="footer-info">Mahasiswa Rekayasa Instrumentasi dan Automasi</p>
            <p class="footer-university">Institut Teknologi Sumatera (ITERA)</p>
            <p class="footer-year">© 2024</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()