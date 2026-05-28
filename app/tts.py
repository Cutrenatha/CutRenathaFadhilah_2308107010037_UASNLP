import os
import re
import sys
import tempfile
import subprocess

# ── Monkeypatch transformers ──────────────────────────────────────────────────
try:
    import transformers.pytorch_utils
    if not hasattr(transformers.pytorch_utils, "isin_mps_friendly"):
        def isin_mps_friendly(elements, test_elements):
            import torch
            if hasattr(torch, "isin"):
                return torch.isin(elements, test_elements)
            return elements in test_elements
        transformers.pytorch_utils.isin_mps_friendly = isin_mps_friendly
except ImportError:
    pass

from TTS.utils.synthesizer import Synthesizer

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
COQUI_DIR     = os.path.join(BASE_DIR, "coqui_utils")
MODEL_PATH    = os.path.join(COQUI_DIR, "checkpoint_1260000-inference.pth")
CONFIG_PATH   = os.path.join(COQUI_DIR, "config.json")
SPEAKERS_PATH = os.path.join(COQUI_DIR, "speakers.pth")

synthesizer = None

if os.path.exists(MODEL_PATH) and os.path.exists(CONFIG_PATH):
    try:
        synthesizer = Synthesizer(
            tts_checkpoint=MODEL_PATH,
            tts_config_path=CONFIG_PATH,
            tts_speakers_file=SPEAKERS_PATH if os.path.exists(SPEAKERS_PATH) else None,
            use_cuda=False
        )
        print("[SUCCESS] Model Coqui TTS berhasil dimuat!")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model Coqui TTS: {e}")
else:
    print(f"[WARNING] File model TTS tidak ditemukan di {COQUI_DIR}.")


def text_to_phoneme(text: str) -> str:
    """
    Konversi teks Indonesia ke fonem untuk model Indonesian-TTS VITS.
    Menangani karakter yang tidak ada di vocabulary model.
    """
    text = text.lower()

    # ── Bersihkan karakter khusus dulu ───────────────────────────────────────
    text = text.replace('\u201c', '').replace('\u201d', '')
    text = text.replace('\u2018', '').replace('\u2019', '')
    text = text.replace('/', ' ').replace('\\', ' ')
    text = text.replace('&', ' dan ').replace('*', '')
    text = text.replace('#', '').replace('@', 'at')
    text = text.replace('-', ' ').replace('_', ' ')
    text = text.replace('(', '').replace(')', '')
    text = text.replace('[', '').replace(']', '')

    # ── Digraf — urutan penting, harus sebelum konsonan tunggal ──────────────
    text = text.replace("ng", "ŋ")
    text = text.replace("ny", "ɲ")
    text = text.replace("sy", "ʃ")
    text = text.replace("kh", "x")
    text = text.replace("gh", "ɡ")

    # ── Konsonan khusus ───────────────────────────────────────────────────────
    text = text.replace("c", "tʃ")
    text = text.replace("j", "dʒ")
    text = text.replace("q", "k")
    text = text.replace("v", "f")
    text = text.replace("z", "s")

    # g — ˈɡ di awal kata, ɡ di tengah
    text = re.sub(r'(?<![a-zəɔɛɪʊŋɲʃɡʒ])g', 'ˈɡ', text)
    text = text.replace("g", "ɡ")

    # y — jj di awal kata, j di tengah/akhir
    text = re.sub(r'(?<![a-zəɔɛɪʊŋɲʃɡʒ])y', 'jj', text)
    text = text.replace("y", "j")

    # ── Vokal ─────────────────────────────────────────────────────────────────
    text = text.replace("e", "ə")
    text = text.replace("o", "ɔ")

    # ── Bersihkan spasi berlebih ──────────────────────────────────────────────
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def text_to_speech(
    text: str,
    output_path: str,
    speaker_name: str = "wibowo"
):
    """
    Konversi teks ke audio .wav menggunakan Coqui TTS Indonesian.

    Args:
        text        : teks respons dari LLM (Bahasa Indonesia)
        output_path : path output file .wav
        speaker_name: speaker ID (default: wibowo)
    """
    if synthesizer is None:
        raise FileNotFoundError("Model Synthesizer TTS belum berhasil dimuat.")

    try:
        # Konversi teks ke fonem
        phoneme_text = text_to_phoneme(text)
        print(f"[TTS] Teks asli  : {text[:80]}")
        print(f"[TTS] Fonem      : {phoneme_text[:80]}")

        # Synthesize audio
        wav_data = synthesizer.tts(phoneme_text, speaker_name=speaker_name)
        synthesizer.save_wav(wav_data, output_path)
        print(f"[TTS] Audio berhasil disimpan: {output_path}")

    except Exception as e:
        raise RuntimeError(f"Gagal melakukan sintesis teks ke suara: {e}")