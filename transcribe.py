import av
import numpy as np
from faster_whisper import WhisperModel

_model = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel("small", device="cpu", compute_type="int8")
    return _model


def _load_audio(file_path: str) -> np.ndarray:
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks = []
    with av.open(file_path) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def transcribe_audio(file_path: str) -> dict:
    model = get_model()
    audio = _load_audio(file_path)
    raw_segments, info = model.transcribe(audio, task="transcribe", vad_filter=True)

    segments = []
    texts = []
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        segments.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": text,
        })
        texts.append(text)

    return {
        "whisper_lang": info.language,
        "text": " ".join(texts),
        "segments": segments,
    }
