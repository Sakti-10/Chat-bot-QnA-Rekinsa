import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from difflib import SequenceMatcher

# ===== KONFIGURASI =====
# Inisialisasi stemmer dan stopword remover
factory = StemmerFactory()
stemmer = factory.create_stemmer()

stop_factory = StopWordRemoverFactory()
stopword_remover = stop_factory.create_stop_word_remover()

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



# ===== FUNGSI PREPROCESSING (VERSI PERBAIKAN) =====

def clean_punctuation(text):
    """Menghapus tanda baca agar teks bersih (ria? -> ria)"""
    # Ganti karakter selain huruf dan angka dengan spasi
    return re.sub(r'[^\w\s]', ' ', text)

def case_folding(text):
    """Mengubah teks menjadi lowercase"""
    return text.lower()

def apply_synonyms(text):
    """Mengganti kata dengan sinonimnya"""
    words = text.split()
    result = []
    
    i = 0
    while i < len(words):
        # ... (kode loop sinonim kamu yang lama biarkan saja di sini) ...
        # Cek phrase 5 kata
        if i + 4 < len(words):
            phrase5 = ' '.join(words[i:i+5])
            if phrase5 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase5])
                i += 5
                continue
        # Cek phrase 4 kata
        if i + 3 < len(words):
            phrase4 = ' '.join(words[i:i+4])
            if phrase4 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase4])
                i += 4
                continue
        # Cek phrase 3 kata
        if i + 2 < len(words):
            phrase3 = ' '.join(words[i:i+3])
            if phrase3 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase3])
                i += 3
                continue
        # Cek phrase 2 kata
        if i + 1 < len(words):
            phrase2 = ' '.join(words[i:i+2])
            if phrase2 in SYNONYM_MAP:
                result.append(SYNONYM_MAP[phrase2])
                i += 2
                continue
        # Cek single word
        word = words[i]
        if word in SYNONYM_MAP:
            result.append(SYNONYM_MAP[word])
        else:
            result.append(word)
        i += 1
    
    return ' '.join(result)

def remove_stopwords(text):
    return stopword_remover.remove(text)

def apply_stemming(text):
    return stemmer.stem(text)

# ===== PREPROCESSING PIPELINE (VERSI FIX) =====
def preprocess_text(text, stopword_remover=None, stemmer=None):
    # 1. Lowercase dulu
    text = case_folding(text)
    
    # 2. HAPUS TANDA BACA (WAJIB DISINI)
    # Ini mengubah "ria?" menjadi "ria "
    text = clean_punctuation(text) 
    
    # 3. Baru ganti sinonim (sekarang "ria" pasti ketemu di map)
    text = apply_synonyms(text)
    
    # 4. Stopword & Stemming
    if stopword_remover:
        text = stopword_remover.remove(text)
    if stemmer:
        text = stemmer.stem(text)
        
    return text

def remove_stopwords(text):
    """Menghapus stopwords"""
    return stopword_remover.remove(text)

def apply_stemming(text):
    """Melakukan stemming"""
    return stemmer.stem(text)

def preprocess_text(text):
    """Pipeline preprocessing lengkap"""
    text = case_folding(text)
    text = apply_synonyms(text)
    text = remove_stopwords(text)
    text = apply_stemming(text)
    return text

# ===== TYPO CORRECTION =====
def get_similarity_ratio(word1, word2):
    """Menghitung similarity ratio antara dua kata"""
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
    
    # Gabungkan vocabulary dataset dengan kata penting
    full_vocab = vocabulary.union(important_terms)

    for word in words:
        # 1. Jika kata sudah ada di vocabulary (kata benar), biarkan
        if word in full_vocab:
            corrected_words.append(word)
            continue
            
        # 2. Jika kata ada di SYNONYM_MAP, biarkan (nanti diurus fungsi synonym)
        if word in SYNONYM_MAP:
            corrected_words.append(word)
            continue

        # 3. Jangan ubah kata yang terlalu pendek (risiko salah tebak tinggi)
        if len(word) < 4: 
            corrected_words.append(word)
            continue

        # 4. Cari kata yang paling mirip
        best_match = word
        best_score = 0
        
        for vocab_word in full_vocab:
            # Optimasi: Lewati jika selisih panjang kata terlalu jauh (>2 huruf)
            if abs(len(word) - len(vocab_word)) > 2:
                continue
                
            score = SequenceMatcher(None, word, vocab_word).ratio()
            
            # Kita cari skor tertinggi
            if score > best_score:
                best_score = score
                best_match = vocab_word
        
        # 5. Hanya ganti jika skor kemiripan sangat tinggi (di atas threshold)
        if best_score >= threshold:
            corrected_words.append(best_match)
        else:
            corrected_words.append(word) # Biarkan asli jika tidak yakin
            
    return ' '.join(corrected_words)

# ===== LOAD DATASET =====
def load_dataset(file_path):
    """Memuat dataset dari file CSV"""
    try:
        df = pd.read_csv(file_path)
        print(f"✓ Dataset berhasil dimuat: {len(df)} entri")
        return df
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return None

# ===== SISTEM Q&A =====
class QASystem:
    def __init__(self, df):
        self.df = df
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        
        # Preprocessing semua pertanyaan di dataset
        print("\n⚙ Melakukan preprocessing dataset...")
        self.df['pertanyaan_clean'] = self.df['pertanyaan'].apply(preprocess_text)
        
        # Build vocabulary untuk typo correction
        all_words = ' '.join(self.df['pertanyaan_clean']).split()
        self.vocabulary = set(all_words)
        
        # Fit TF-IDF
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['pertanyaan_clean'])
        print("✓ Sistem Q&A siap digunakan!")
        print(f"✓ Vocabulary size: {len(self.vocabulary)} kata")
        print(f"✓ TF-IDF features: {self.tfidf_matrix.shape[1]}")
    
    def answer_question(self, question, threshold=0.3, show_details=False):
        """Menjawab pertanyaan dengan preprocessing dan typo correction"""
        # Preprocessing pertanyaan
        question_clean = preprocess_text(question)
        
        # Typo correction
        question_corrected = correct_typo(question_clean, self.vocabulary)
        
        if show_details:
            print(f"\n📝 Detail Preprocessing:")
            print(f"   Original  : {question}")
            print(f"   Cleaned   : {question_clean}")
            print(f"   Corrected : {question_corrected}")
        
        # Transform ke TF-IDF
        question_vector = self.vectorizer.transform([question_corrected])
        
        # Hitung cosine similarity
        similarities = cosine_similarity(question_vector, self.tfidf_matrix)[0]
        
        # Ambil top 5 index dengan similarity tertinggi
        top_indices = np.argsort(similarities)[-5:][::-1]
        best_idx = top_indices[0]
        best_score = similarities[best_idx]
        
        if show_details:
            print(f"   Similarity: {best_score:.4f}")
            print(f"\n   🏆 Top 5 Matches:")
            for i, idx in enumerate(top_indices, 1):
                score = similarities[idx]
                print(f"   {i}. Score: {score:.4f} - {self.df.iloc[idx]['pertanyaan'][:60]}...")
        
        # Return hasil
        if best_score >= threshold:
            return {
                'jawaban': self.df.iloc[best_idx]['jawaban'],
                'pertanyaan_match': self.df.iloc[best_idx]['pertanyaan'],
                'score': best_score,
                'found': True
            }
        else:
            return {
                'jawaban': "Maaf, tidak ditemukan jawaban yang relevan untuk pertanyaan Anda.",
                'pertanyaan_match': None,
                'score': best_score,
                'found': False
            }

# ===== MAIN PROGRAM =====
def main():
    # Load dataset
    print("="*60)
    print("SISTEM QUESTION ANSWERING - PRODI RIA")
    print("="*60)
    
    df = load_dataset('dataset_qna.csv')
    
    if df is None:
        return
    
    # Tampilkan 5 data pertama
    print("\n📊 5 Data Pertama dari Dataset:")
    print("-"*60)
    for i in range(min(5, len(df))):
        print(f"\n{i+1}. Pertanyaan: {df.iloc[i]['pertanyaan']}")
        print(f"   Jawaban: {df.iloc[i]['jawaban'][:100]}...")
    
    # Inisialisasi sistem Q&A
    qa_system = QASystem(df)
    
    # Testing dengan berbagai variasi pertanyaan
    print("\n" + "="*60)
    print("TESTING SISTEM Q&A")
    print("="*60)
    
    test_questions = [
        "Apa itu sensor?",
        "Apa itu rekinsa?",  # synonym dari RIA
        "apa itu program studi rekinsa?",  # synonym dari prodi RIA
        "apa fugsi sensor?",  # typo: fugsi -> fungsi
        "Bagaimana cara kerja aktuatore?",  # typo: aktuatore -> aktuator
        "Apa itu RIA?",
        "Sebutkan jenis sensor",
        "Siapa yang membuat alat ini?",
        "Bagaimana cara merangkai senser?",  # typo: senser -> sensor
        "Apa itu instrumentasi dan automasi?"  # synonym dari RIA
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Pertanyaan: {question}")
        print("-"*60)
        result = qa_system.answer_question(question, show_details=True)
        
        if result['found']:
            print(f"✓ Jawaban: {result['jawaban'][:150]}...")
            print(f"✓ Match dengan: {result['pertanyaan_match']}")
        else:
            print(f"✗ {result['jawaban']}")
    
    # Interactive mode
    print("\n" + "="*60)
    print("MODE INTERAKTIF")
    print("="*60)
    print("Ketik 'exit' atau 'quit' untuk keluar\n")
    
    while True:
        question = input("❓ Tanya: ").strip()
        
        if question.lower() in ['exit', 'quit', 'keluar']:
            print("\n👋 Terima kasih telah menggunakan sistem Q&A!")
            break
        
        if not question:
            continue
        
        result = qa_system.answer_question(question, show_details=False)
        
        if result['found']:
            print(f"💡 Jawab: {result['jawaban']}")
            print(f"   (Score: {result['score']:.4f})\n")
        else:
            print(f"❌ {result['jawaban']}")
            print(f"   (Score: {result['score']:.4f})\n")

if __name__ == "__main__":
    main()