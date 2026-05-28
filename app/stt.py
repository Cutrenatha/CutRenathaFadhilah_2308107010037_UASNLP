import os
import sys
import uuid
import tempfile
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WHISPER_DIR = os.path.join(BASE_DIR, "whisper.cpp")

binary_ext = ".exe" if sys.platform == "win32" else ""

possible_paths = [
    os.path.join(WHISPER_DIR, "build", "bin", "Release", f"whisper-cli{binary_ext}"),
    os.path.join(WHISPER_DIR, "build", "bin", f"whisper-cli{binary_ext}"),
    os.path.join(WHISPER_DIR, f"whisper-cli{binary_ext}"),
]

WHISPER_BINARY = None

for path in possible_paths:
    if os.path.exists(path):
        WHISPER_BINARY = path
        break

if WHISPER_BINARY is None:
    raise FileNotFoundError("whisper-cli tidak ditemukan")

WHISPER_MODEL_PATH = os.path.join(
    WHISPER_DIR,
    "models",
    "ggml-large-v3-turbo.bin"
)

if not os.path.exists(WHISPER_MODEL_PATH):
    raise FileNotFoundError("Model Whisper tidak ditemukan")

# OPTIMAL WINDOWS
CPU_THREADS = "6"

print(f"[STT] Binary : {WHISPER_BINARY}")
print(f"[STT] Model  : {WHISPER_MODEL_PATH}")
print(f"[STT] Threads: {CPU_THREADS}")


def transcribe_speech_to_text(file_bytes: bytes, file_ext: str = ".wav") -> str:

    with tempfile.TemporaryDirectory() as tmpdir:

        audio_path = os.path.join(
            tmpdir,
            f"{uuid.uuid4()}{file_ext}"
        )

        output_base = os.path.join(tmpdir, "result")
        output_txt = f"{output_base}.txt"

        with open(audio_path, "wb") as f:
            f.write(file_bytes)

        cmd = [
            WHISPER_BINARY,

            "-m", WHISPER_MODEL_PATH,
            "-f", audio_path,

            "-otxt",
            "-of", output_base,

            "--no-timestamps",

            # THREAD
            "-t", CPU_THREADS,

            # SPEED
            "--beam-size", "1",
            "--best-of", "1",

            # NO CONSOLE SPAM
            "-np",

            "--prompt",
            "Percakapan bahasa Indonesia Inggris Arab."
        ]

        try:

            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=300
            )

        except subprocess.TimeoutExpired:
            return "[ERROR] Whisper timeout"

        except subprocess.CalledProcessError as e:
            return f"[ERROR] Whisper failed: {e}"

        try:

            with open(output_txt, "r", encoding="utf-8") as f:
                result = f.read().strip()

            result = result.replace("[BLANK_AUDIO]", "").strip()

            return result

        except:
            return "[ERROR] File transkripsi tidak ditemukan"