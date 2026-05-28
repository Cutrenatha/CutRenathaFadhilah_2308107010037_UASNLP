"""
analisis_pipeline.py
Pipeline Evaluasi S2S Code-Switching ID-EN-AR
"""

import os
import sys
import json
import time
import datetime
import requests

BACKEND_HEALTH_CHECK = "http://127.0.0.1:8000/docs"
BACKEND_URL = "http://127.0.0.1:8000/voice-chat-with-text"

CLEAN_AUDIO_DIR = "data/corpus/audio_clean"

LOG_DIR = "log"
TRANSCRIPT_DIR = "data/corpus/transcripts"

RESULTS_FILE = os.path.join(LOG_DIR, "analisis_hasil.json")
REPORT_FILE = os.path.join(LOG_DIR, "analisis_report.txt")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)


def load_previous_results():

    if not os.path.exists(RESULTS_FILE):
        return []

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except:
        return []


def save_results(results):

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )


def already_processed(results, filename):

    for r in results:
        if (
            r["filename"] == filename
            and r["success"] is True
        ):
            return True

    return False


def run_pipeline(audio_path):

    filename = os.path.basename(audio_path)
    base_name = os.path.splitext(filename)[0]

    print(f"\n[{filename}]")

    start_total = time.time()

    try:

        with open(audio_path, "rb") as f:

            response = requests.post(
                BACKEND_URL,
                files={
                    "file": (
                        filename,
                        f,
                        "audio/wav"
                    )
                },
                timeout=300
            )

        response.raise_for_status()

        data = response.json()

    except requests.exceptions.Timeout:

        print("  ERROR: timeout")

        return {
            "filename": filename,
            "success": False,
            "transcript": "",
            "llm_response": "",
            "stt_latency_s": None,
            "llm_latency_s": None,
            "tts_latency_s": None,
            "latency_s": None,
            "timestamp": datetime.datetime.now().isoformat(),
            "error": "timeout"
        }

    except Exception as e:

        print(f"  ERROR: {e}")

        return {
            "filename": filename,
            "success": False,
            "transcript": "",
            "llm_response": "",
            "stt_latency_s": None,
            "llm_latency_s": None,
            "tts_latency_s": None,
            "latency_s": None,
            "timestamp": datetime.datetime.now().isoformat(),
            "error": str(e)
        }

    latency = round(time.time() - start_total, 2)

    transcript = data.get("transcript", "").strip()
    llm_response = data.get("llm_response", "").strip()

    stt_latency = data.get("stt_latency_s")
    llm_latency = data.get("llm_latency_s")
    tts_latency = data.get("tts_latency_s")

    txt_path = os.path.join(
        TRANSCRIPT_DIR,
        f"{base_name}.txt"
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"  STT : {transcript}")
    print(f"  LLM : {llm_response}")

    print(
        f"  ⏱   : total={latency}s  "
        f"stt={stt_latency}s  "
        f"llm={llm_latency}s  "
        f"tts={tts_latency}s"
    )

    return {
        "filename": filename,
        "success": True,
        "transcript": transcript,
        "llm_response": llm_response,
        "stt_latency_s": stt_latency,
        "llm_latency_s": llm_latency,
        "tts_latency_s": tts_latency,
        "latency_s": latency,
        "timestamp": datetime.datetime.now().isoformat(),
        "error": None
    }


def generate_report(results):

    success = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    avg_total = round(
        sum(r["latency_s"] for r in success)
        / len(success),
        2
    ) if success else 0

    avg_stt = round(
        sum(r["stt_latency_s"] for r in success)
        / len(success),
        2
    ) if success else 0

    avg_llm = round(
        sum(r["llm_latency_s"] for r in success)
        / len(success),
        2
    ) if success else 0

    avg_tts = round(
        sum(r["tts_latency_s"] for r in success)
        / len(success),
        2
    ) if success else 0

    report = f"""
============================================================
LAPORAN ANALISIS PIPELINE
============================================================

Tanggal : {datetime.datetime.now().strftime("%d-%m-%Y %H:%M")}

Total Audio : {len(results)}
Sukses     : {len(success)}
Gagal      : {len(failed)}

Rata-rata Latency:
- Total : {avg_total}s
- STT   : {avg_stt}s
- LLM   : {avg_llm}s
- TTS   : {avg_tts}s

============================================================
"""

    return report


def main():

    print("\n===================================================")
    print("PIPELINE EVALUASI S2S")
    print("===================================================\n")

    try:

        requests.get(
            BACKEND_HEALTH_CHECK,
            timeout=5
        ).raise_for_status()

        print("[INFO] Backend aktif ✓")

    except:

        print("[ERROR] Backend belum jalan")
        sys.exit(1)

    if not os.path.exists(CLEAN_AUDIO_DIR):

        print("[ERROR] Folder audio tidak ditemukan")
        sys.exit(1)

    audio_files = sorted([
        os.path.join(CLEAN_AUDIO_DIR, f)
        for f in os.listdir(CLEAN_AUDIO_DIR)
        if f.lower().endswith(".wav")
    ])

    print(f"[INFO] Total Audio : {len(audio_files)}")

    results = load_previous_results()

    processed_count = len([
        r for r in results
        if r["success"]
    ])

    print(f"[INFO] Sudah diproses : {processed_count}")

    try:

        for idx, path in enumerate(audio_files, 1):

            filename = os.path.basename(path)

            if already_processed(results, filename):

                print(f"\n[SKIP] {filename}")
                continue

            print(f"\n── [{idx}/{len(audio_files)}] ────────────────────────")

            result = run_pipeline(path)

            results.append(result)

            save_results(results)

            report = generate_report(results)

            with open(REPORT_FILE, "w", encoding="utf-8") as f:
                f.write(report)

            time.sleep(1)

    except KeyboardInterrupt:

        print("\n\n[STOP] Pipeline dihentikan user")
        save_results(results)

        sys.exit(0)

    print("\n===================================================")
    print("SELESAI")
    print("===================================================")

    print(f"JSON   : {RESULTS_FILE}")
    print(f"TXT    : {TRANSCRIPT_DIR}")
    print(f"REPORT : {REPORT_FILE}")


if __name__ == "__main__":
    main()