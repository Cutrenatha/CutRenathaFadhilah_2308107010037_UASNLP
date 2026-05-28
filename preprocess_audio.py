"""
preprocess_audio.py
===================

Preprocessing audio corpus menggunakan FFmpeg.

INPUT:
- data/corpus/audio_raw/

OUTPUT:
- data/corpus/audio_clean/

Format output:
- WAV PCM 16-bit
- Mono
- 16000 Hz
- Maksimal 30 detik

Jalankan:
python preprocess_audio.py
"""

import os
import sys
import json
import datetime
import subprocess

# ======================================================
# CONFIG
# ======================================================

RAW_AUDIO_DIR = "data/corpus/audio_raw"
CLEAN_AUDIO_DIR = "data/corpus/audio_clean"

LOG_DIR = "log"

PREPROC_LOG = os.path.join(LOG_DIR, "preprocess_log.json")

TARGET_SR = 16000
TARGET_CH = 1
MAX_DURATION = 30

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CLEAN_AUDIO_DIR, exist_ok=True)

# ======================================================
# CHECK FFMPEG
# ======================================================

def check_ffmpeg():

    try:

        result = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5
        )

        return result.returncode == 0

    except Exception:
        return False


# ======================================================
# CONVERT AUDIO
# ======================================================

def convert_audio(input_path, output_path):

    temp_output = output_path + ".tmp.wav"

    command = [
        "ffmpeg",
        "-y",

        "-err_detect", "ignore_err",

        "-i", input_path,

        "-ac", str(TARGET_CH),

        "-ar", str(TARGET_SR),

        "-acodec", "pcm_s16le",

        "-t", str(MAX_DURATION),

        temp_output
    ]

    try:

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60
        )

        if result.returncode != 0:

            if os.path.exists(temp_output):
                os.remove(temp_output)

            return {
                "success": False,
                "error": result.stderr
            }

        os.replace(temp_output, output_path)

        return {
            "success": True,
            "error": None
        }

    except subprocess.TimeoutExpired:

        if os.path.exists(temp_output):
            os.remove(temp_output)

        return {
            "success": False,
            "error": "FFmpeg timeout"
        }

    except Exception as e:

        if os.path.exists(temp_output):
            os.remove(temp_output)

        return {
            "success": False,
            "error": str(e)
        }


# ======================================================
# MAIN
# ======================================================

def preprocess_all():

    print("\n" + "="*70)
    print(" PREPROCESS AUDIO CORPUS ")
    print("="*70)

    # cek ffmpeg
    if not check_ffmpeg():

        print("\n[ERROR] FFmpeg tidak ditemukan!")
        sys.exit(1)

    # cek folder raw
    if not os.path.exists(RAW_AUDIO_DIR):

        print(f"\n[ERROR] Folder tidak ditemukan:")
        print(RAW_AUDIO_DIR)

        sys.exit(1)

    # ambil semua file audio
    audio_files = sorted([
        f for f in os.listdir(RAW_AUDIO_DIR)
        if f.lower().endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg"))
    ])

    total = len(audio_files)

    success_count = 0
    error_count = 0

    log_results = []

    print(f"\n[INFO] Total audio : {total}")
    print(f"[INFO] Raw audio   : {RAW_AUDIO_DIR}")
    print(f"[INFO] Clean audio : {CLEAN_AUDIO_DIR}\n")

    # ======================================================
    # PROCESS
    # ======================================================

    for i, filename in enumerate(audio_files, 1):

        input_path = os.path.join(RAW_AUDIO_DIR, filename)

        base_name = os.path.splitext(filename)[0]

        output_filename = base_name + ".wav"

        output_path = os.path.join(CLEAN_AUDIO_DIR, output_filename)

        print(f"[{i:04d}/{total:04d}] Processing: {filename}")

        result = convert_audio(input_path, output_path)

        if result["success"]:

            print(f"  [SUCCESS] -> {output_filename}")

            success_count += 1

            log_results.append({
                "input": filename,
                "output": output_filename,
                "status": "success"
            })

        else:

            print("  [ERROR]")
            print(result["error"][:200])

            error_count += 1

            log_results.append({
                "input": filename,
                "output": output_filename,
                "status": "error",
                "error": result["error"]
            })

    # ======================================================
    # SAVE LOG
    # ======================================================

    with open(PREPROC_LOG, "w", encoding="utf-8") as f:

        json.dump({
            "timestamp": datetime.datetime.now().isoformat(),
            "total": total,
            "success": success_count,
            "error": error_count,
            "results": log_results
        }, f, ensure_ascii=False, indent=2)

    # ======================================================
    # SUMMARY
    # ======================================================

    print("\n" + "="*70)
    print(" PREPROCESSING SELESAI ")
    print("="*70)

    print(f"Total audio : {total}")
    print(f"Berhasil    : {success_count}")
    print(f"Gagal       : {error_count}")

    print(f"\nLog:")
    print(PREPROC_LOG)

    print("="*70 + "\n")


# ======================================================
# RUN
# ======================================================

if __name__ == "__main__":
    preprocess_all()