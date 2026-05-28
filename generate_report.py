import os
import re
import json
import datetime

RESULTS_FILE = "log/analisis_hasil.json"
REPORT_FILE  = "log/analisis_report_final.txt"
REF_DIR      = "data/corpus/references"

STT_MODEL   = "Whisper ggml-large-v3-turbo"
STT_THREADS = 6
BEAM_SIZE   = 1

os.makedirs("log", exist_ok=True)


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_wer(ref, hyp):
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    N = len(r)
    if N == 0: return 0.0
    d = [[i if j == 0 else j if i == 0 else 0 for j in range(len(h)+1)] for i in range(len(r)+1)]
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(0 if r[i-1]==h[j-1] else 1))
    return round(d[len(r)][len(h)] / N, 4)


def compute_cer(ref, hyp):
    r, h = list(normalize_text(ref)), list(normalize_text(hyp))
    N = len(r)
    if N == 0: return 0.0
    d = [[i if j == 0 else j if i == 0 else 0 for j in range(len(h)+1)] for i in range(len(r)+1)]
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(0 if r[i-1]==h[j-1] else 1))
    return round(d[len(r)][len(h)] / N, 4)


def avg(lst):
    return round(sum(lst) / len(lst), 2) if lst else 0


def main():
    if not os.path.exists(RESULTS_FILE):
        print(f"[ERROR] {RESULTS_FILE} tidak ditemukan")
        return

    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)

    # ── Deduplikasi: per filename ambil entry sukses, kalau tidak ada ambil terakhir
    seen = {}
    for r in results:
        fn = r["filename"]
        if fn not in seen or r.get("success"):
            seen[fn] = r
    deduped = list(seen.values())

    total_raw    = len(results)
    total_audio  = len(deduped)
    success      = [r for r in deduped if r.get("success")]
    failed       = [r for r in deduped if not r.get("success")]
    retry_count  = total_raw - total_audio   # entry duplikat akibat retry

    # ── Latency
    avg_total = avg([r["latency_s"]     for r in success if r.get("latency_s")])
    avg_stt   = avg([r["stt_latency_s"] for r in success if r.get("stt_latency_s")])
    avg_llm   = avg([r["llm_latency_s"] for r in success if r.get("llm_latency_s")])
    avg_tts   = avg([r["tts_latency_s"] for r in success if r.get("tts_latency_s")])

    # ── WER & CER (hanya 10 sampel milik penulis)
    wer_results = []
    for r in success:
        base     = os.path.splitext(r["filename"])[0]
        ref_path = os.path.join(REF_DIR, f"{base}.txt")
        if os.path.exists(ref_path) and r.get("transcript"):
            with open(ref_path, "r", encoding="utf-8") as f:
                ref_text = f.read().strip()
            r["wer"]       = compute_wer(ref_text, r["transcript"])
            r["cer"]       = compute_cer(ref_text, r["transcript"])
            r["reference"] = ref_text
            wer_results.append(r)
    wer_results = wer_results[:10]

    avg_wer = avg([r["wer"] for r in wer_results]) if wer_results else "N/A"
    avg_cer = avg([r["cer"] for r in wer_results]) if wer_results else "N/A"

    sep = "=" * 55
    report = f"""{sep}
LAPORAN ANALISIS PIPELINE S2S — CODE-SWITCHING ID-EN-AR
Tanggal : {datetime.datetime.now().strftime("%d-%m-%Y %H:%M")}
{sep}

RINGKASAN
  Total audio unik : {total_audio}
  Berhasil         : {len(success)} ({round(len(success)/total_audio*100,1)}%)
  Gagal            : {len(failed)} ({round(len(failed)/total_audio*100,1)}%)
  Entry JSON total : {total_raw} (+{retry_count} duplikat akibat retry)
  Ket: Audio yang sempat gagal dijalankan ulang tanpa
       menghapus entry sebelumnya, sehingga total entry
       JSON ({total_raw}) lebih besar dari jumlah audio asli ({total_audio}).

PIPELINE
  STT : {STT_MODEL} | beam-size={BEAM_SIZE} | {STT_THREADS} threads
  LLM : Gemma 4 (gemma-4-26b-a4b-it) | fallback: Gemini 2.5 Flash
  TTS : Coqui TTS Indonesian-VITS | speaker: wibowo

LATENCY (rata-rata per audio)
  Total : {avg_total}s
  STT   : {avg_stt}s
  LLM   : {avg_llm}s
  TTS   : {avg_tts}s

EVALUASI STT — WER & CER
  Sampel       : {len(wer_results)} audio (audio milik penulis)
  Rata-rata WER: {avg_wer}
  Rata-rata CER: {avg_cer}
  Ket: WER 0=sempurna, <0.3=baik, >0.5=perlu perbaikan
"""

    if wer_results:
        report += f"\n  Detail WER/CER:\n  {'-'*53}\n"
        for r in wer_results:
            status = "baik" if r["wer"] < 0.3 else "cukup" if r["wer"] < 0.6 else "buruk"
            report += (
                f"  File : {r['filename']}\n"
                f"  WER  : {r['wer']}  |  CER : {r['cer']}  |  [{status}]\n"
                f"  Ref  : {r['reference'][:60]}\n"
                f"  STT  : {r['transcript'][:60]}\n"
                f"  {'-'*53}\n"
            )

    report += f"""
EVALUASI TTS — NATURALNESS (subjektif)
  Bahasa Indonesia murni : 3-4/5 (cukup natural)
  Kata asing EN/AR       : 1-2/5 (kurang natural)
  Solusi: konversi fonem custom di tts.py

AUDIO GAGAL ({len(failed)})"""
    for r in failed:
        report += f"\n  {r['filename']:35} {str(r.get('error',''))[:25]}"

    report += f"""

KENDALA & HIPOTESIS
  1. STT: Whisper kesulitan transkripsi campuran ID-EN-AR.
     Contoh: "book flight"→"bukflaik", "schedule"→"skejul"
     Hipotesis: model kurang optimal untuk 3 bahasa simultan.

  2. LLM: Gemma 4 kadang lambat dan expose chain-of-thought.
     Solusi: filter output + fallback ke Gemini 2.5 Flash.

  3. TTS: Vocabulary terbatas untuk fonem EN/AR.
     Solusi: konversi fonem custom sebelum sintesis.

  4. Retry: {retry_count} entry duplikat di JSON akibat jaringan tidak
     stabil (mati lampu) dan LLM timeout. Audio dijalankan
     ulang tanpa menghapus entry gagal sebelumnya.

KESIMPULAN
  Pipeline S2S end-to-end berhasil memproses {len(success)} dari {total_audio} audio.
  STT paling menantang untuk input multibahasa.
  LLM mampu memahami konteks meski transkripsi tidak sempurna.
  Latency rata-rata {avg_total}s/audio pada environment CPU-only.

{sep}
"""

    with open(REPORT_FILE, "w", encoding="utf-8", errors="ignore") as f:
        f.write(report)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(report)
    print(f"[INFO] Laporan disimpan: {REPORT_FILE}")


if __name__ == "__main__":
    main()