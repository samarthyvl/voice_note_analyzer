import os
import tempfile
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from transcribe import transcribe_audio
from language import detect_main_language
from analyze import analyze_transcript

app = FastAPI()

ALLOWED_EXTENSIONS = {".wav", ".mp3"}


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    filename = file.filename or "audio.wav"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={
                "file_name": filename,
                "transcription": None,
                "analysis": None,
                "status": "error",
                "warnings": [f"Unsupported file type '{ext}'. Only .wav and .mp3 are allowed."],
            },
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            if not content:
                return JSONResponse(
                    status_code=400,
                    content={
                        "file_name": filename,
                        "transcription": None,
                        "analysis": None,
                        "status": "error",
                        "warnings": ["Uploaded file is empty."],
                    },
                )
            tmp.write(content)
            tmp_path = tmp.name

        stt = transcribe_audio(tmp_path)
        text = stt["text"]
        segments = stt["segments"]

        if not text:
            return {
                "file_name": filename,
                "transcription": {
                    "language": None,
                    "text": "",
                    "segments": [],
                },
                "analysis": None,
                "status": "no_speech",
                "warnings": ["No speech detected in the audio file."],
            }

        main_lang = detect_main_language(text, stt["whisper_lang"])
        analysis, warnings = analyze_transcript(text)

        return {
            "file_name": filename,
            "transcription": {
                "language": main_lang,
                "text": text,
                "segments": segments,
            },
            "analysis": analysis,
            "status": "success",
            "warnings": warnings,
        }

    except Exception as exc:
        return JSONResponse(
            status_code=422,
            content={
                "file_name": filename,
                "transcription": None,
                "analysis": None,
                "status": "error",
                "warnings": [f"Failed to process audio file: {exc}"],
            },
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
