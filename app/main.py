import os
import time
import uuid
import base64
import shutil
import tempfile
import traceback
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse

from app.stt import transcribe_speech_to_text
from app.llm import generate_response
from app.tts import text_to_speech

app = FastAPI(title="Voice Chatbot API")

def uuid_name() -> str:
    return f"{uuid.uuid4()}.wav"


# ── Endpoint 1: return audio saja (untuk Gradio) ─────────────────────────────
@app.post("/voice-chat")
async def voice_chat_endpoint(
    file: UploadFile = File(...),
    mode: str = Form("normalize")   # <-- tambahan: preserve | normalize | translate
):
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Hanya file .wav yang diterima")

    if mode not in ("preserve", "normalize", "translate"):
        mode = "normalize"

    temp_dir         = tempfile.gettempdir()
    input_temp_path  = os.path.join(temp_dir, f"input_{uuid_name()}")
    output_temp_path = os.path.join(temp_dir, f"output_{uuid_name()}")

    try:
        with open(input_temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        with open(input_temp_path, "rb") as f:
            audio_bytes = f.read()

        print("[INFO] STT...")
        transcript = transcribe_speech_to_text(audio_bytes, file_ext=".wav")
        if "[ERROR]" in transcript or not transcript.strip():
            raise RuntimeError(f"STT gagal: {transcript}")
        print(f"[STT] {transcript}")

        print(f"[INFO] LLM (mode={mode})...")
        llm_response = generate_response(transcript, mode=mode)
        if "[ERROR]" in llm_response:
            raise RuntimeError(f"LLM gagal: {llm_response}")
        print(f"[LLM] {llm_response}")

        print("[INFO] TTS...")
        text_to_speech(llm_response, output_temp_path, speaker_name="wibowo")
        print("[INFO] TTS selesai")

        return FileResponse(
            path=output_temp_path,
            media_type="audio/wav",
            filename="assistant_response.wav"
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

    finally:
        if os.path.exists(input_temp_path):
            try: os.remove(input_temp_path)
            except Exception: pass


# ── Endpoint 2: return JSON (transcript + llm + latency) untuk analisis ──────
@app.post("/voice-chat-with-text")
async def voice_chat_with_text(
    file: UploadFile = File(...),
    mode: str = Form("normalize")   # <-- tambahan: preserve | normalize | translate
):
    if mode not in ("preserve", "normalize", "translate"):
        mode = "normalize"

    temp_dir         = tempfile.gettempdir()
    input_temp_path  = os.path.join(temp_dir, f"input_{uuid_name()}")
    output_temp_path = os.path.join(temp_dir, f"output_{uuid_name()}")

    try:
        with open(input_temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        with open(input_temp_path, "rb") as f:
            audio_bytes = f.read()

        # STT
        print("[INFO] STT...")
        t0 = time.time()
        transcript = transcribe_speech_to_text(audio_bytes, file_ext=".wav")
        stt_latency = round(time.time() - t0, 2)
        if "[ERROR]" in transcript or not transcript.strip():
            raise RuntimeError(f"STT gagal: {transcript}")
        print(f"[STT] {transcript}  ({stt_latency}s)")

        # LLM
        print(f"[INFO] LLM (mode={mode})...")
        t1 = time.time()
        llm_response = generate_response(transcript, mode=mode)
        llm_latency = round(time.time() - t1, 2)
        if "[ERROR]" in llm_response:
            raise RuntimeError(f"LLM gagal: {llm_response}")
        print(f"[LLM] {llm_response}  ({llm_latency}s)")

        # TTS
        print("[INFO] TTS...")
        t2 = time.time()
        text_to_speech(llm_response, output_temp_path, speaker_name="wibowo")
        tts_latency = round(time.time() - t2, 2)
        print(f"[TTS] selesai  ({tts_latency}s)")

        # Encode audio ke base64
        with open(output_temp_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "transcript":    transcript,
            "llm_response":  llm_response,
            "mode":          mode,
            "audio_base64":  audio_b64,
            "stt_latency_s": stt_latency,
            "llm_latency_s": llm_latency,
            "tts_latency_s": tts_latency,
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(input_temp_path):
            try: os.remove(input_temp_path)
            except Exception: pass