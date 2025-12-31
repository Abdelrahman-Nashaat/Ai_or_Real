# AI vs Real Detection System

A production-ready system for detecting whether images or videos are AI-generated or real.

## System Architecture

```
┌─────────────────┐
│   React Frontend │
│  (Upload UI)     │
└────────┬─────────┘
         │ HTTP/REST
         ▼
┌─────────────────────────────────────┐
│         FastAPI Backend              │
│  ┌───────────────────────────────┐  │
│  │   Upload Endpoints             │  │
│  │   - POST /detect/image         │  │
│  │   - POST /detect/video         │  │
│  └───────────┬─────────────────────┘  │
│              ▼                         │
│  ┌───────────────────────────────┐    │
│  │   Detection Router             │    │
│  │   - Route to Image/Video       │    │
│  └───────────┬─────────────────────┘  │
│              │                         │
│    ┌─────────┴─────────┐               │
│    ▼                   ▼                │
│  ┌──────────┐      ┌──────────┐        │
│  │  Image   │      │  Video   │        │
│  │ Detector │      │ Detector │        │
│  └────┬─────┘      └────┬─────┘        │
│       │                 │              │
│       ▼                 ▼              │
│  ┌───────────────────────────────┐    │
│  │   Detection Pipeline           │    │
│  │   - Artifact Analysis          │    │
│  │   - Metadata Extraction        │    │
│  │   - Model Signatures           │    │
│  │   - Temporal Analysis (video)  │    │
│  └───────────┬─────────────────────┘  │
│              ▼                         │
│  ┌───────────────────────────────┐    │
│  │   ML Models                    │    │
│  │   - CNN/ViT Classifiers        │    │
│  │   - Deepfake Detection Models  │    │
│  └───────────┬─────────────────────┘  │
│              ▼                         │
│  ┌───────────────────────────────┐    │
│  │   Result Aggregator            │    │
│  │   - Confidence Score           │    │
│  │   - Explanation Generator      │    │
│  └───────────────────────────────┘    │
└─────────────────────────────────────┘
```

## Features

### Image Detection
- **Visual Artifacts**: Analysis of hands, eyes, textures, lighting, reflections
- **Metadata Analysis**: EXIF data extraction and validation
- **Model Signatures**: Detection of common AI model artifacts (Stable Diffusion, Midjourney, DALL·E)

### Video Detection
- **Frame-by-Frame Analysis**: Temporal consistency checks
- **Face Consistency**: Tracking facial features across frames
- **Blinking Patterns**: Natural vs synthetic blinking detection
- **Lip-Sync Analysis**: Audio-visual synchronization
- **Temporal Inconsistencies**: Frame-to-frame artifact detection

## Installation

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install FFmpeg (required for video processing)
# Windows: Download from https://ffmpeg.org/download.html
# macOS: brew install ffmpeg
# Linux: sudo apt-get install ffmpeg

# Start the backend server
cd backend
python -m uvicorn main:app --reload --port 8000

# Start the frontend (in a new terminal)
cd frontend
npm install
npm start
```

## API Endpoints

### POST /detect/image
Upload an image for detection.

**Request**: multipart/form-data with `file` field

**Response**:
```json
{
  "classification": "AI-generated" | "Real",
  "confidence": 0.85,
  "explanation": {
    "artifacts": ["Hand anomalies detected", "Inconsistent lighting"],
    "metadata": "EXIF data missing",
    "signals": ["Stable Diffusion signature detected"]
  }
}
```

### POST /detect/video
Upload a video for detection.

**Request**: multipart/form-data with `file` field

**Response**:
```json
{
  "classification": "AI-generated" | "Real",
  "confidence": 0.92,
  "explanation": {
    "temporal_inconsistencies": ["Frame 45-67: Face shape changes"],
    "face_consistency": "Low",
    "blinking_pattern": "Abnormal",
    "lip_sync": "Mismatch detected",
    "signals": ["Deepfake model signature detected"]
  }
}
```

## Model Selection Rationale

### Image Detection Models
1. **EfficientNet-B0**: Lightweight CNN for artifact detection
2. **Vision Transformer (ViT)**: Attention-based model for global inconsistencies
3. **Custom CNN**: Trained on AI-generated vs real image datasets

### Video Detection Models
1. **XceptionNet**: Pre-trained on FaceForensics++ for deepfake detection
2. **MesoNet**: Lightweight deepfake detection model
3. **Temporal CNN**: For frame-to-frame consistency analysis

## Project Structure

```
.
├── backend/
│   ├── main.py                 # FastAPI application
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── image_detector.py   # Image detection pipeline
│   │   └── video_detector.py   # Video detection pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── image_models.py     # Image detection models
│   │   └── video_models.py     # Video detection models
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── metadata.py         # EXIF/metadata extraction
│   │   ├── artifacts.py        # Artifact detection utilities
│   │   └── preprocessing.py    # Image/video preprocessing
│   └── config.py               # Configuration
├── frontend/
│   ├── src/
│   │   ├── App.js
│   │   ├── components/
│   │   │   ├── ImageUpload.js
│   │   │   ├── VideoUpload.js
│   │   │   └── Results.js
│   │   └── index.js
│   └── package.json
├── requirements.txt
└── README.md
```

## TODO: Improving Accuracy

1. **Dataset Collection**: Gather diverse datasets of AI-generated and real content
2. **Model Fine-tuning**: Fine-tune pretrained models on specific AI model outputs
3. **Ensemble Methods**: Combine multiple models for better accuracy
4. **Active Learning**: Implement feedback loop for continuous improvement
5. **Real-time Processing**: Optimize for real-time video analysis
6. **Edge Cases**: Handle low-quality, compressed, or edited media
7. **Adversarial Robustness**: Test against adversarial attacks
8. **Explainability**: Enhance explanation generation with visualizations

