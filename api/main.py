import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from torchvision import transforms
from PIL import Image
import io
import os
import sys
import logging
from datetime import datetime

# =========================
# Logging Configuration
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# =========================
# Path setup
# =========================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from model import ImageClassifier  # Import your model

# =========================
# App Initialization
# =========================
app = FastAPI(title="🧠 Advanced Image Classification API", version="2.0")

# =========================
# Static Folder for UI
# =========================
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# =========================
# Device and Model Setup
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImageClassifier(num_classes=4)
model.to(device)
model.eval()

# =========================
# Load Checkpoint Safely
# =========================
ckpt_dir = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
checkpoint_candidates = [
    os.path.join(ckpt_dir, "best_model.pth"),
    os.path.join(ckpt_dir, "model_epoch2.pth"),
    os.path.join(ckpt_dir, "model_epoch1.pth"),
]

ckpt_path = next((p for p in checkpoint_candidates if os.path.exists(p)), None)

if ckpt_path:
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    logging.info(f"✅ Loaded model from: {ckpt_path}")
else:
    logging.warning("⚠️ No checkpoint found. Model running with random weights.")

# =========================
# Classes
# =========================
classes = ["cat", "dog", "bike", "car"]

# =========================
# Image Transform
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =========================
# Helper Function
# =========================
def predict_image(image_bytes: bytes):
    """Predict the class of a single image"""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    return classes[pred.item()], conf.item()

# =========================
# Routes
# =========================
@app.get("/", response_class=HTMLResponse)
async def home():
    """Main upload page"""
    return """
    <html>
        <head>
            <title>Advanced Image Classifier</title>
            <style>
                body { font-family: 'Segoe UI'; text-align: center; margin-top: 100px; background-color: #f4f4f4; }
                .container { background: white; padding: 30px; display: inline-block; border-radius: 20px;
                             box-shadow: 0px 4px 12px rgba(0,0,0,0.1); }
                input[type=file] { margin: 10px; padding: 10px; border-radius: 10px; }
                input[type=submit] { background-color: #007BFF; color: white; border: none; padding: 10px 20px;
                                     border-radius: 10px; cursor: pointer; }
                input[type=submit]:hover { background-color: #0056b3; }
                h1 { color: #333; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🧠 Advanced Image Classifier</h1>
                <form action="/predict" method="post" enctype="multipart/form-data">
                    <input type="file" name="files" accept="image/*" multiple required>
                    <br>
                    <input type="submit" value="Upload & Predict">
                </form>
            </div>
        </body>
    </html>
    """

@app.post("/predict", response_class=HTMLResponse)
async def predict(files: list[UploadFile] = File(...)):
    """Predict for one or multiple images"""
    results_html = ""
    for file in files:
        try:
            contents = await file.read()
            label, confidence = predict_image(contents)
            results_html += f"""
                <div style='margin:20px;'>
                    <h3>📸 {file.filename}</h3>
                    <p><strong>Prediction:</strong> {label}</p>
                    <p><strong>Confidence:</strong> {confidence*100:.2f}%</p>
                </div>
                <hr>
            """
        except Exception as e:
            logging.error(f"Error predicting {file.filename}: {e}")
            raise HTTPException(status_code=500, detail=f"Error processing {file.filename}")

    return HTMLResponse(content=f"""
        <html>
            <head>
                <title>Prediction Results</title>
                <style>
                    body {{ font-family: 'Segoe UI'; background-color: #f9f9f9; text-align:center; }}
                    .results {{ margin: 50px auto; background: #fff; padding: 20px; width: 60%;
                                border-radius: 15px; box-shadow: 0 3px 10px rgba(0,0,0,0.1); }}
                    a {{ text-decoration: none; color: #007BFF; }}
                </style>
            </head>
            <body>
                <div class="results">
                    <h2>Prediction Results</h2>
                    {results_html}
                    <a href="/">🔙 Upload Another Image</a>
                </div>
            </body>
        </html>
    """)

@app.post("/api/predict", response_class=JSONResponse)
async def api_predict(file: UploadFile = File(...)):
    """JSON API endpoint for programmatic access"""
    try:
        contents = await file.read()
        label, confidence = predict_image(contents)
        return JSONResponse(content={
            "filename": file.filename,
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logging.error(f"API error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/info", response_class=JSONResponse)
async def model_info():
    """Get model and environment info"""
    return {
        "model_type": str(model.__class__.__name__),
        "device": str(device),
        "classes": classes,
        "checkpoint_loaded": bool(ckpt_path),
        "checkpoint_path": ckpt_path or "None",
        "version": "2.0"
    }

# =========================
# Run App
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
