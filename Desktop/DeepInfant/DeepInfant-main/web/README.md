# Web UI for DeepInfant 🚼

This small FastAPI app provides a web frontend to upload a baby-cry audio file and get a prediction from the repo model.

How to run

1. Ensure dependencies are installed (venv activated):

   ```bash
   pip install -r requirements.txt
   pip install fastapi uvicorn python-multipart
   ```

2. Start the server:

   ```bash
   python run_web.py
   # or
   python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
   ```

3. Open your browser to: http://127.0.0.1:8000 and upload an audio file (.wav/.mp3/.caf/.3gp)

API

- POST /predict - multipart form field `file` (audio upload). Returns JSON {"label":..., "confidence":...}

Notes

- The server uses the `deepinfant.pth` checkpoint at repo root. If you have a trained checkpoint, place it at the repo root or at the project path.
- For production use, run under a process manager and optionally behind a reverse proxy. Ensure CORS or authentication as needed.

UI

- The web UI now uses Jinja2 templates and includes an `/about` page and a friendly 404 page. Static assets are served from `/static`.
