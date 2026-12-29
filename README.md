# Voice Note Analyzer

Simple FastAPI app that takes a `.wav` or `.mp3` voice note, transcribes it locally, and pulls out a summary, sentiment, and action items.

## How to run

Install the packages:
```bash
pip install -r requirements.txt
```

Start the server:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` in your browser, open `POST /analyze`, upload a `.wav` or `.mp3` file, and hit Execute.

Note: the first request downloads the Whisper and Qwen models (~1.5 GB total), so it takes a few minutes. After that they stay cached locally.

## Models used

- `faster-whisper` (`small`, int8 on CPU): picked this because it runs well on CPU without needing a GPU and gives segment timestamps.
- `Qwen/Qwen2.5-0.5B-Instruct` (`transformers` on CPU): small open-source model that runs directly in Python without needing Ollama or any external API.

## Known limits

- Whisper `small` can misspell some Romanized Gujarati or Hindi words.
- Language detection for Romanized text is based on a keyword list, so it falls back to `gujarati` if it is unsure.
- Running the LLM on CPU takes a few seconds per file.
