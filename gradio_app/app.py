import os
import base64
import tempfile
import requests
import gradio as gr
import scipy.io.wavfile

BACKEND_URL = "http://localhost:8000/voice-chat-with-text"

def voice_chat(audio, mode):
    if audio is None:
        return None, "Tidak ada audio.", "", ""

    sr, audio_data = audio

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmpfile:
        scipy.io.wavfile.write(tmpfile.name, sr, audio_data)
        audio_path = tmpfile.name

    try:
        with open(audio_path, "rb") as f:
            files    = {"file": ("voice.wav", f, "audio/wav")}
            data     = {"mode": mode}
            response = requests.post(
                BACKEND_URL,
                files=files,
                data=data,
                timeout=600
            )

        if response.status_code == 200:
            result       = response.json()
            transcript   = result.get("transcript", "")
            llm_response = result.get("llm_response", "")
            audio_b64    = result.get("audio_base64", "")
            latency_info = (
                f"STT: {result.get('stt_latency_s', '-')}s  |  "
                f"LLM: {result.get('llm_latency_s', '-')}s  |  "
                f"TTS: {result.get('tts_latency_s', '-')}s"
            )

            output_path = os.path.join(tempfile.gettempdir(), "tts_output.wav")
            with open(output_path, "wb") as f:
                f.write(base64.b64decode(audio_b64))

            return output_path, transcript, llm_response, latency_info

        else:
            return None, f"Error {response.status_code}", response.text, ""

    except requests.exceptions.Timeout:
        return None, "Timeout — coba lagi", "", ""
    except requests.exceptions.ConnectionError:
        return None, "Backend mati — jalankan uvicorn dulu!", "", ""
    except Exception as e:
        return None, f"Error: {str(e)}", "", ""
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


with gr.Blocks(title="Voice CS Chatbot") as demo:
    gr.Markdown("# 🎙️ Code-Switching Voice Chatbot")
    gr.Markdown("**Pipeline**: Audio → Whisper STT → Gemma/Gemini LLM → Coqui TTS → Audio")
    gr.Markdown("---")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Input")
            audio_input = gr.Audio(
                sources="microphone",
                type="numpy",
                label="Rekam pertanyaan kamu"
            )
            mode_selector = gr.Radio(
                choices=["normalize", "preserve", "translate"],
                value="normalize",
                label="Mode Respons LLM",
                info="normalize = Bahasa Indonesia | preserve = pertahankan code-switching | translate = terjemahkan"
            )
            submit_btn = gr.Button("Kirim ke Pipeline", variant="primary")

        with gr.Column():
            gr.Markdown("### Output")
            audio_output = gr.Audio(
                type="filepath",
                label="Jawaban suara dari sistem"
            )
            latency_box = gr.Textbox(
                label="Latency per tahap",
                interactive=False
            )

    gr.Markdown("---")

    with gr.Row():
        with gr.Column():
            transcript_box = gr.Textbox(
                label="Hasil STT — Whisper",
                placeholder="Transkripsi audio kamu akan muncul di sini...",
                interactive=False,
                lines=3
            )
        with gr.Column():
            llm_box = gr.Textbox(
                label="Respons LLM — Gemma / Gemini",
                placeholder="Jawaban teks dari model akan muncul di sini...",
                interactive=False,
                lines=3
            )

    submit_btn.click(
        fn=voice_chat,
        inputs=[audio_input, mode_selector],
        outputs=[audio_output, transcript_box, llm_box, latency_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)