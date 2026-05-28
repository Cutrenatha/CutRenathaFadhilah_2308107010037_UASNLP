# Voice CS System — UAS NLP: Code-Switching Speech-to-Speech Pipeline

Proyek UAS Mata Kuliah **Pemrosesan Bahasa Alami (NLP)** — Semester Genap 2025/2026

Sistem multilingual **Speech-to-Speech (S2S) end-to-end** yang menerima ujaran code-switching Bahasa Indonesia, Inggris, dan Arab, memprosesnya melalui pipeline **STT → LLM → TTS**, dan menghasilkan respons suara kembali.

---

## Alur Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INPUT                               │
│             Audio .wav (code-switching ID/EN/AR)                │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                     1. STT — Whisper.cpp                        │
│         Transkripsi audio → teks mentah multibahasa             │
│                                                                 │
│  "Can you help aku arrange transport dari Jeddah tomorrow"      │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  2. LLM — Gemini API                            │
│         Teks masuk → respons kontekstual (3 mode)               │
│                                                                 │
│  MODE normalize  → jawab full Bahasa Indonesia                  │
│  MODE preserve   → pertahankan pola code-switching              │
│  MODE translate  → terjemahkan input lalu jawab                 │
│                                                                 │
│  Primary : gemma-4-26b-a4b-it                                   │
│  Fallback: gemini-2.5-flash  (jika rate limit)                  │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  3. TTS — Coqui TTS                             │
│         Teks respons → konversi fonem → audio .wav              │
│                                                                 │
│  Model  : Indonesian-VITS                                       │
│  Speaker: wibowo                                                │
│  Custom fonem untuk kata EN/AR agar lebih natural               │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                       OUTPUT                                    │
│          Audio respons .wav + teks transkripsi                  │
└─────────────────────────────────────────────────────────────────┘
```

**Catatan alur:** Teks dari STT tidak langsung masuk TTS — teks masuk ke LLM dulu untuk menghasilkan respons, baru respons LLM yang disintesis ke suara oleh TTS.

---

## Fitur Utama

- **STT** — Transkripsi audio menggunakan `whisper.cpp` (model `ggml-large-v3-turbo`)
- **LLM** — Generasi respons kontekstual via Google Gemini API (`gemma-4-26b-a4b-it` + fallback `gemini-2.5-flash`)
- **TTS** — Sintesis suara Bahasa Indonesia menggunakan Coqui TTS (Indonesian-VITS, speaker `wibowo`)
- **Mode respons**: `preserve` (pertahankan code-switching), `normalize` (normalisasi ke BI), `translate`
- **Gradio UI** — Antarmuka web interaktif untuk demo pipeline secara langsung
- **Pipeline analisis** — Skrip evaluasi batch terhadap seluruh korpus audio

---

## Struktur Proyek

```
voice-cs-system/
├── app/
│   ├── main.py              # FastAPI: endpoint /voice-chat & /voice-chat-with-text
│   ├── stt.py               # STT: whisper.cpp wrapper
│   ├── llm.py               # LLM: Gemini API (multi-key, fallback)
│   ├── tts.py               # TTS: Coqui TTS + konversi fonem Indonesia
│   ├── whisper.cpp/         # Binary & model whisper.cpp 
│   └── coqui_utils/
│       ├── config.json
│       ├── checkpoint_1260000-inference.pth
│       └── speakers.pth
│
├── gradio_app/
│   └── app.py               # Frontend Gradio (port 7860)
│
├── data/
│   ├── corpus/
│   │   ├── audio_raw/       # Audio asli yang direkam
│   │   ├── audio_clean/     # Audio setelah preprocessing FFmpeg (16kHz mono WAV)
│   │   ├── transcripts/     # Hasil transkripsi Whisper per audio
│   │   └── references/      # Referensi teks ground-truth untuk evaluasi WER/CER
│   └── manifests/
│
├── log/
│   ├── analisis_hasil.json        # Hasil pipeline seluruh audio (JSON)
│   ├── analisis_report.txt        # Laporan teks ringkasan
│   └── analisis_report_final.txt  # Laporan final dengan WER/CER
│
├── analisis_pipeline.py     # Pipeline evaluasi batch — kirim semua audio ke backend
├── preprocess_audio.py      # Preprocessing audio: konversi ke WAV 16kHz mono
├── generate_report.py       # Generate laporan WER/CER dari hasil analisis
├── requirements.txt
├── .env                     # API Key Gemini 
├── .gitignore
└── README.md
```

---

## Setup & Instalasi

### 1. Virtual Environment

```bash
python3 -m venv env
source env/bin/activate        # Linux / macOS
env\Scripts\activate           # Windows

pip install -r requirements.txt
```

> Gunakan **Python 3.10 atau 3.11** untuk kompatibilitas penuh semua library.

### 2. Whisper.cpp

```bash
git clone https://github.com/ggml-org/whisper.cpp.git app/whisper.cpp
cd app/whisper.cpp
cmake -B build
cmake --build build --config Release

./models/download-ggml-model.sh large-v3-turbo
```

### 3. API Key Gemini

Buat file `.env` di root proyek:

```
GEMINI_API_KEY_1=your_api_key_here
GEMINI_API_KEY_2=optional_backup_key
```

> Dapatkan API key di [Google AI Studio](https://aistudio.google.com/).

### 4. Model Coqui TTS

Letakkan file model di `app/coqui_utils/`:
- `checkpoint_1260000-inference.pth`
- `config.json`
- `speakers.pth`

> Setelah install `coqui-tts`, sesuaikan versi transformers:
> ```bash
> pip install transformers>=4.50
> ```

---

## Menjalankan Sistem

```bash
# Terminal 1 — Backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend Gradio
python gradio_app/app.py
# Buka: http://localhost:7860
```

---

## Pipeline Analisis & Evaluasi

```bash
# 1. Preprocessing audio
python preprocess_audio.py

# 2. Jalankan pipeline batch (backend harus aktif)
python analisis_pipeline.py

# 3. Generate laporan WER/CER
python generate_report.py
```

---

## Korpus Code-Switching

Konvensi penamaan: `{id}_{utteranceid}.wav` — contoh: `2337_audio01.wav`

Jenis ujaran: CS Mostly ID (2 wajib), CS Mostly EN (2 wajib), CS Mostly AR (2 wajib), Free-pick (4+)

---

## Hasil Eksperimen (Ringkasan)

| Metrik | Nilai |
|--------|-------|
| Total audio unik | 571 |
| Entry JSON total | 583 (+12 duplikat retry) |
| Berhasil | 571 (100%) |
| Rata-rata latency | 115.51 detik/audio |
| STT latency | ~49.89 detik |
| LLM latency | ~45.46 detik |
| TTS latency | ~20.07 detik |
| WER rata-rata (10 sampel) | 0.13 |
| CER rata-rata (10 sampel) | 0.03 |

> Environment CPU-only tanpa GPU/CUDA. Entry JSON lebih banyak dari audio karena audio yang sempat gagal (jaringan tidak stabil / LLM timeout) dijalankan ulang tanpa menghapus entry error sebelumnya.

---

## Teknologi

| Komponen | Teknologi |
|----------|-----------|
| STT | whisper.cpp (`ggml-large-v3-turbo`) |
| LLM | Gemini API — `gemma-4-26b-a4b-it` + fallback `gemini-2.5-flash` |
| TTS | Coqui TTS Indonesian-VITS (speaker: wibowo) |
| Backend | FastAPI + Uvicorn |
| Frontend | Gradio |
| Preprocessing | FFmpeg via subprocess |