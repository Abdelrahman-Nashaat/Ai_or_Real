# Quick Start Guide

This guide will help you get the AI vs Real Detection System up and running quickly.

## Prerequisites

- Python 3.8 or higher
- Node.js 14 or higher (for frontend)
- FFmpeg (for video processing)

### Installing FFmpeg

**Windows:**
1. Download from https://ffmpeg.org/download.html
2. Extract and add to PATH

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

## Installation

### 1. Clone/Setup Project

```bash
cd "F:\AI of Fake"
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note:** If you encounter issues with `dlib` or `face-recognition`, you may need to install them separately:

**Windows:**
```bash
pip install cmake
pip install dlib
pip install face-recognition
```

**macOS/Linux:**
```bash
# Install system dependencies first
# macOS: brew install cmake
# Linux: sudo apt-get install cmake

pip install dlib
pip install face-recognition
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

## Running the System

### Option 1: Run Backend Only (API)

```bash
# From project root
cd backend
python -m uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

### Option 2: Run Full Stack (Backend + Frontend)

**Terminal 1 - Backend:**
```bash
cd backend
python -m uvicorn main:app --reload --port 8000
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm start
```

The frontend will open at `http://localhost:3000`

## Testing the API

### Using cURL

**Test Image Detection:**
```bash
curl -X POST "http://localhost:8000/detect/image" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/image.jpg"
```

**Test Video Detection:**
```bash
curl -X POST "http://localhost:8000/detect/video" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@path/to/your/video.mp4"
```

### Using Python

```python
import requests

# Test image detection
with open('test_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/detect/image',
        files={'file': f}
    )
    print(response.json())

# Test video detection
with open('test_video.mp4', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/detect/video',
        files={'file': f}
    )
    print(response.json())
```

## API Response Format

### Image Detection Response

```json
{
  "classification": "AI-generated",
  "confidence": 0.85,
  "explanation": {
    "artifacts": [
      "Hand anomalies detected",
      "Inconsistent lighting"
    ],
    "metadata": {
      "has_exif": false,
      "anomalies": [
        "No EXIF data found (common in AI-generated images)"
      ]
    },
    "signals": [
      "Possible Stable Diffusion signature"
    ],
    "model_prediction": {
      "classification": "AI-generated",
      "confidence": 0.82
    }
  }
}
```

### Video Detection Response

```json
{
  "classification": "AI-generated",
  "confidence": 0.92,
  "explanation": {
    "temporal_inconsistencies": [
      "Low temporal consistency (score: 0.35)"
    ],
    "face_consistency": "Low",
    "face_consistency_score": 0.42,
    "face_anomalies": [
      "Face position varies significantly across frames"
    ],
    "blinking_pattern": "Abnormal",
    "blink_rate": 0.2,
    "lip_sync": "No mismatch detected",
    "lip_sync_note": "Audio required for accurate lip-sync analysis",
    "metadata": {
      "anomalies": []
    },
    "signals": [
      "Temporal consistency: 0.35",
      "Model prediction: AI-generated (0.88)"
    ]
  }
}
```

## Troubleshooting

### Common Issues

1. **Import Errors**
   - Make sure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version: `python --version` (should be 3.8+)

2. **FFmpeg Not Found**
   - Ensure FFmpeg is installed and in PATH
   - Test with: `ffmpeg -version`

3. **CUDA/GPU Issues**
   - The system defaults to CPU. To use GPU:
     - Install PyTorch with CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
     - Set environment variable: `export CUDA_AVAILABLE=true` (Linux/Mac) or `set CUDA_AVAILABLE=true` (Windows)

4. **Port Already in Use**
   - Change port in `backend/main.py` or use: `uvicorn main:app --port 8001`

5. **Frontend Connection Issues**
   - Ensure backend is running on port 8000
   - Check CORS settings in `backend/main.py`
   - Update `API_URL` in frontend components if using different port

## Next Steps

1. **Improve Accuracy**: See `TODO.md` for tasks to improve detection accuracy
2. **Fine-tune Models**: Train models on your specific datasets
3. **Add Models**: Integrate additional pretrained models (see `MODEL_SELECTION.md`)
4. **Deploy**: Set up for production deployment

## Production Deployment

For production deployment, consider:

1. **Use Production Server**: Replace `uvicorn` with `gunicorn` + `uvicorn workers`
2. **Add Authentication**: Implement API key authentication
3. **Rate Limiting**: Add rate limiting to prevent abuse
4. **Caching**: Cache model predictions for repeated requests
5. **Monitoring**: Add logging and monitoring
6. **Load Balancing**: Use multiple workers for high traffic

Example production command:
```bash
gunicorn backend.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

