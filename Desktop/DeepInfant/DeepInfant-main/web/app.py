from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException
from pathlib import Path
import shutil
import uuid
import os
import subprocess
import sys

# Add parent directory to path to import predict
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import the predictor from repo
from predict import InfantCryPredictor

app = FastAPI(title="DeepInfant Web Predict")

# Serve static files
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

# Initialize predictor (loads model once)
MODEL_PATH = Path(__file__).parent.parent / 'deepinfant_fixed.pth'
if not MODEL_PATH.exists():
    # fallback to original model
    MODEL_PATH = Path(__file__).parent.parent / 'deepinfant.pth'
if not MODEL_PATH.exists():
    # fallback to current folder checkpoint
    MODEL_PATH = Path('deepinfant.pth')

predictor = InfantCryPredictor(model_path=str(MODEL_PATH))

# Serve simple frontend via Jinja templates
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/home", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "home.html")

@app.get("/about", response_class=HTMLResponse)
def about(request: Request):
    return templates.TemplateResponse(request, "about.html")

@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return templates.TemplateResponse(request, "404.html", status_code=404)
    return JSONResponse({"detail": str(exc.detail)}, status_code=exc.status_code)

@app.post("/predict")
async def predict(file: UploadFile = File(...), force: bool = False):
    # Save upload to disk (accept any audio blob; try to process with librosa)
    tmp_dir = Path("uploads")
    tmp_dir.mkdir(exist_ok=True)
    # use provided filename if available, else a random name with .wav
    fname = file.filename or f"{uuid.uuid4().hex}.wav"
    tmp_name = tmp_dir / fname

    # Save upload to disk
    try:
        with tmp_name.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    finally:
        file.file.close()

    # If uploaded file isn't a WAV, try converting with ffmpeg to a WAV at 16k mono
    converted_tmp = None
    process_path = tmp_name
    try:
        if tmp_name.suffix.lower() != '.wav':
            converted_tmp = tmp_dir / (tmp_name.stem + '.wav')
            # Run ffmpeg if available
            try:
                proc = subprocess.run([
                    'ffmpeg', '-y', '-i', str(tmp_name), '-ar', '16000', '-ac', '1', str(converted_tmp)
                ], capture_output=True, text=True, check=False)
                if proc.returncode == 0 and converted_tmp.exists():
                    process_path = converted_tmp
                else:
                    # If conversion failed, leave process_path as original and allow librosa to try
                    process_path = tmp_name
            except FileNotFoundError:
                # ffmpeg not installed; proceed and let librosa attempt to read the original file
                process_path = tmp_name
    except Exception:
        # ignore conversion errors and proceed
        process_path = tmp_name

    forced = False
    try:
        label, confidence = predictor.predict(str(process_path), skip_cry_detection=force)
        # If detector rejected the audio and user didn't force, auto-retry once with skip=True
        if (label == 'no_cry_found') and (not force):
            try:
                forced_label, forced_conf = predictor.predict(str(tmp_name), skip_cry_detection=True)
                # promote forced prediction only when model returns a class
                if forced_label != 'no_cry_found':
                    label, confidence = forced_label, forced_conf
                    forced = True
            except Exception:
                # ignore errors during forced retry
                pass
    except Exception as e:
        # Clean up and return error
        try:
            tmp_name.unlink()
        except Exception:
            pass
        # also remove converted file if created
        if converted_tmp and converted_tmp.exists():
            try:
                converted_tmp.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=str(e))

    # remove temp file(s)
    try:
        tmp_name.unlink()
    except Exception:
        pass
    if converted_tmp and converted_tmp.exists():
        try:
            converted_tmp.unlink()
        except Exception:
            pass

    resp = {"label": label, "confidence": confidence}
    if forced:
        resp['forced'] = True
        resp['note'] = 'Prediction returned after detector blocked (auto-forced).'
    
    # Add remedies for the predicted cry type (ensure a non-empty list of strings)
    try:
        rems = predictor.get_remedies(label)
        # Normalize to list of strings
        if isinstance(rems, dict):
            # prefer values if a dict was returned unexpectedly
            rems = list(rems.values())
        if not isinstance(rems, list):
            rems = [str(rems)] if rems is not None else []
        # fallback when empty
        if len(rems) == 0:
            rems = ['No suggested remedies available.']
        resp['remedies'] = rems
    except Exception:
        resp['remedies'] = ['No suggested remedies available.']

    # Debug: dump last response to disk so frontend/server mismatch can be inspected
    try:
        import json
        debug_path = Path(__file__).parent.parent / 'last_predict_debug.json'
        with debug_path.open('w', encoding='utf-8') as fh:
            json.dump(resp, fh, ensure_ascii=False, indent=2)
    except Exception:
        pass

    return JSONResponse(resp)
