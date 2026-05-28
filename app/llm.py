import os
import re
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

PRIMARY_MODEL  = "gemma-4-26b-a4b-it"
FALLBACK_MODEL = "gemini-2.5-flash"

API_KEYS = [k for k in [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3"),
    os.getenv("GEMINI_API_KEY_4"),
    os.getenv("GEMINI_API_KEY_5"),
] if k]

if API_KEYS:
    print(f"[INFO] Total API Key aktif : {len(API_KEYS)}")
    print(f"[INFO] Primary model       : {PRIMARY_MODEL}")
    print(f"[INFO] Fallback model      : {FALLBACK_MODEL}")
else:
    print("[ERROR] Tidak ada API Key ditemukan di .env")

SYSTEM_PROMPTS = {
    "preserve" : "Kamu asisten multibahasa. Jawab 2-3 kalimat campur Indonesia-Inggris-Arab sesuai input. Jangan gunakan simbol / \\ & * # dan jangan tulis 'Draft', 'Option', atau penomoran apapun. Langsung tulis jawaban saja.",
    "normalize": "Kamu asisten berbahasa Indonesia. Jawab 2-3 kalimat Bahasa Indonesia saja. Langsung ke poin, berikan solusi nyata. DILARANG menulis Input, Transliteration, Note, However, User asks, User wants, Wait, Let me, Looking at, Let's assume, atau apapun selain jawaban itu sendiri. DILARANG menerjemahkan atau menganalisis input. Jangan gunakan simbol / \\ & * # dan jangan tulis Draft, Option, atau penomoran apapun. Langsung tulis jawaban saja.",
    "translate": "Kamu asisten penerjemah. Pahami input lalu jawab dalam Bahasa Indonesia 2-3 kalimat. DILARANG menulis Input, Note, User asks, reasoning, atau analisis sebelum menjawab. Jangan gunakan simbol / \\ & * # dan jangan tulis Draft, Option, atau penomoran apapun. Langsung tulis jawaban saja.",
}

client = None

ID_WORDS = {
    'saya', 'anda', 'bisa', 'untuk', 'dengan', 'yang', 'dan', 'ke',
    'di', 'dari', 'ini', 'itu', 'atau', 'juga', 'sudah', 'akan',
    'dapat', 'mohon', 'silakan', 'segera', 'langsung', 'gunakan',
    'coba', 'buka', 'tidak', 'ada', 'pada', 'bahwa', 'saat', 'agar',
    'jika', 'maka', 'karena', 'namun', 'tetapi', 'setelah', 'perlu'
}

SKIP_PATTERNS = [
    r'^user wants', r'^user asks', r'^constraint', r'^solution:',
    r'^option \d', r'^\*option', r'^no symbols', r'^i cannot',
    r'^i can ', r'^language:', r'^style:', r'^length:', r'^answer in',
    r'^get straight', r'^do not use', r'is fine\.$',
    r'^\(\d+ sentence', r'^note:', r'^remember:', r'^instructions:',
    r'^however', r'^wait,', r"^let's assume", r"^looking at",
    r"^let me", r"^i need to", r"^i'll", r"^i will",
    r"^this (seems|looks|appears|might|could|is)",
    r"^the user", r"^assuming", r"^interpret",
    r"^it (seems|looks|appears|might|could)",
    r"^since", r"^given that", r"^based on",
    r'^input:', r'^transliterat', r'^\(transliterat',
    r'^draft\s*\d*\s*:', r'^draft\s*\d+',
    r'^option\s*\d*\s*:', r'^opsi\s*\d*\s*:',
    r'^pilihan\s*\d*\s*:', r'^versi\s*\d*\s*:',
    r'^alternatif\s*\d*\s*:', r'^jawaban\s*\d*\s*:',
    r'^\d+[\.\)]\s',
]


def _remove_drafts(text: str) -> str:
    draft_pattern = re.compile(r'draft\s*\d+\s*:', re.IGNORECASE)
    if not draft_pattern.search(text):
        return text
    parts = draft_pattern.split(text)
    if len(parts) >= 2:
        first_draft = parts[1].strip()
        first_draft = re.split(r'\n{2,}', first_draft)[0].strip()
        return first_draft
    return text


def _clean_response(text: str) -> str:
    """Filter chain-of-thought Gemma, ambil jawaban Indonesia saja."""

    text = _remove_drafts(text)

    lines = [l.strip() for l in text.split('\n') if l.strip()]

    final_lines = []
    for line in lines:
        line_lower = line.lower()
        skip = any(re.search(p, line_lower) for p in SKIP_PATTERNS)
        if skip:
            continue
        words = set(line_lower.split())
        if words & ID_WORDS:
            clean = re.sub(r'^\*+\s*', '', line).strip()
            clean = re.sub(r'\*+', '', clean).strip()
            if clean:
                final_lines.append(clean)

    if final_lines:
        result = ' '.join(final_lines[:3])
        return re.sub(r'\s+', ' ', result).strip()

    # Fallback: ambil kalimat Indonesia dari teks asli
    sentences = re.split(r'(?<=[.!?])\s+', text)
    id_sentences = []
    for sent in sentences:
        words = set(sent.lower().split())
        if words & ID_WORDS:
            clean = re.sub(r'\*+', '', sent).strip()
            if clean:
                id_sentences.append(clean)
    if id_sentences:
        return ' '.join(id_sentences[:3])

    clean = re.sub(r'\*+', '', text).strip()
    return re.sub(r'\s+', ' ', clean).strip()


def _extract_text(response):
    try:
        if hasattr(response, "text") and response.text:
            return _clean_response(response.text.strip())
    except:
        pass
    try:
        text = response.candidates[0].content.parts[0].text.strip()
        return _clean_response(text)
    except:
        pass
    return ""


def _call_model(model_name: str, prompt: str, mode: str) -> str:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPTS[mode],
        max_output_tokens=300,
        temperature=0.4,
    )

    wrapped_prompt = (
        f"[PERINTAH: Jawab langsung dalam Bahasa Indonesia 2-3 kalimat. "
        f"JANGAN tulis Input, Transliteration, Note, However, User asks, "
        f"atau apapun selain jawaban itu sendiri.]\n\n"
        f"{prompt}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=[types.Content(role="user", parts=[types.Part(text=wrapped_prompt)])],
        config=config,
    )
    text = _extract_text(response)
    if not text:
        raise Exception("Response kosong dari model")
    return text.strip()


def generate_response(prompt: str, mode: str = "normalize") -> str:
    global client

    if not API_KEYS:
        return "Maaf, API Key tidak ditemukan."
    if mode not in SYSTEM_PROMPTS:
        mode = "normalize"

    print(f"\n[LLM] Mode aktif : {mode}")
    last_error = None

    for idx, api_key in enumerate(API_KEYS):
        masked = f"{api_key[:6]}...{api_key[-4:]}"
        print(f"\n[LLM] Menggunakan API KEY #{idx+1}")
        print(f"[LLM] Key : {masked}")

        try:
            client = genai.Client(api_key=api_key)

            try:
                print(f"[LLM] Model : {PRIMARY_MODEL}")
                response_text = _call_model(PRIMARY_MODEL, prompt, mode)
                print("[LLM] SUCCESS PRIMARY")
                print(f"[LLM] Response : {response_text}")
                return response_text

            except Exception as e1:
                print("[LLM] PRIMARY ERROR")
                print(str(e1))
                if "429" in str(e1) or "quota" in str(e1).lower() or "limit" in str(e1).lower():
                    print("[LLM] Rate limit primary")
                    time.sleep(2)

                try:
                    print(f"[LLM] Fallback : {FALLBACK_MODEL}")
                    response_text = _call_model(FALLBACK_MODEL, prompt, mode)
                    print("[LLM] SUCCESS FALLBACK")
                    print(f"[LLM] Response : {response_text}")
                    return response_text

                except Exception as e2:
                    print("[LLM] FALLBACK ERROR")
                    print(str(e2))
                    last_error = e2
                    continue

        except Exception as e:
            print("[LLM] API CLIENT ERROR")
            print(str(e))
            last_error = e
            continue

    print("\n[LLM] SEMUA API KEY GAGAL")
    if last_error:
        print(f"[LLM] Last Error : {last_error}")
    time.sleep(5)
    return "Maaf, sistem sedang sibuk saat ini. Silakan coba beberapa saat lagi."