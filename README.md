# AI Based Plant Disease System

CIS-315 Introduction to AI - Final Project. Upload a photo of a **potato, tomato or corn leaf** and the
system predicts the disease (or "healthy"), shows a Matplotlib confidence chart, and gives symptoms,
treatment and prevention tips.

## Features
- Web GUI (Flask): drag-and-drop upload, model selector, result page
- Two CNN models: MobileNetV2 and EfficientNetB0 (transfer learning), plus a side-by-side compare mode
- Matplotlib visualisations: top-5 confidence chart, model comparison, training curves dashboard
- OOP backend: `ImageProcessor`, `DiseasePredictor`, `ChartBuilder`

## Dataset
PlantWild V1 (Hugging Face `uqtwei2/PlantWild`). 11 classes from potato, tomato and corn.
Cleaning (Notebook 01) removed images under 100 px and conflicting-label duplicates, leaving
2,409 images (1,709 train / 234 val / 466 test). Images are resized to 224x224 RGB.

## Project structure
```
app.py                  Flask routes
src/image_processor.py  validation + preprocessing
src/disease_predictor.py model loading + inference
src/disease_information.py symptoms / treatment / prevention text
src/visualizer.py       Matplotlib charts
templates/              base, index, result, dashboard
static/                 style.css, app.js
models/                 mobilenetv2_final.keras, efficientnetb0_final.keras,
                        training_history.json, class_names.json
notebooks/              01-04 (data prep, training, evaluation)
```

## Setup (local)
```bash
git clone <your-repo-url> && cd AI_Based_Plant_Disease_System
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
# put the trained model files + class_names.json in models/
python app.py
```
Open http://127.0.0.1:5000

## Setup (Kaggle)
See the instructions at the top of `run_kaggle.py`.

## Important: preprocessing must match training
Edit `MODEL_REGISTRY` in `src/disease_predictor.py` if needed:
- `mobilenet_v2` -> pixels scaled to [-1, 1]
- `rescale` -> pixels / 255
- `none` -> raw 0-255 (EfficientNet, or any model with a built-in Rescaling layer)
