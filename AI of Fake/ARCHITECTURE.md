# System Architecture

## Overview

The AI vs Real Detection System is a modular, production-ready application that detects whether images or videos are AI-generated or real. The system combines multiple detection techniques including deep learning models, artifact analysis, metadata inspection, and temporal consistency checks.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client Layer                             │
│  ┌──────────────────┐              ┌──────────────────┐         │
│  │  React Frontend  │              │  API Clients     │         │
│  │  (Web UI)        │              │  (Python, cURL)  │         │
│  └────────┬─────────┘              └────────┬─────────┘         │
│           │                                  │                   │
└───────────┼──────────────────────────────────┼───────────────────┘
            │                                  │
            │         HTTP/REST API            │
            │                                  │
┌───────────▼──────────────────────────────────▼───────────────────┐
│                      FastAPI Backend                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              API Endpoints                                │   │
│  │  - POST /detect/image                                     │   │
│  │  - POST /detect/video                                     │   │
│  │  - GET  /health                                           │   │
│  └────────────────────┬─────────────────────────────────────┘   │
│                       │                                         │
│  ┌────────────────────▼─────────────────────────────────────┐   │
│  │           Detection Router                                │   │
│  │  Routes requests to appropriate detector                  │   │
│  └────────────────────┬─────────────────────────────────────┘   │
│                       │                                         │
│        ┌──────────────┴──────────────┐                          │
│        │                             │                          │
│  ┌─────▼──────┐              ┌──────▼──────┐                   │
│  │   Image    │              │   Video     │                    │
│  │  Detector  │              │  Detector   │                   │
│  └─────┬──────┘              └──────┬──────┘                   │
│        │                             │                          │
└────────┼─────────────────────────────┼──────────────────────────┘
         │                             │
         │                             │
┌────────▼─────────────────────────────▼──────────────────────────┐
│                    Detection Pipeline                            │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Preprocessing Layer                                      │  │
│  │  - Image normalization & resizing                        │  │
│  │  - Video frame extraction                                │  │
│  │  - Face detection                                        │  │
│  └────────────────────┬─────────────────────────────────────┘  │
│                       │                                         │
│  ┌────────────────────▼─────────────────────────────────────┐  │
│  │  Analysis Layer                                           │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │  │
│  │  │   Artifact   │  │   Metadata    │  │   Temporal   │  │  │
│  │  │  Detection   │  │  Extraction   │  │  Analysis    │  │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  │  │
│  └────────────────────┬─────────────────────────────────────┘  │
│                       │                                         │
│  ┌────────────────────▼─────────────────────────────────────┐  │
│  │  ML Model Layer                                           │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │  │
│  │  │ EfficientNet │  │  Temporal CNN │  │  Custom CNN   │  │  │
│  │  │  (Images)    │  │  (Videos)     │  │  (Signatures) │  │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  │  │
│  └────────────────────┬─────────────────────────────────────┘  │
│                       │                                         │
│  ┌────────────────────▼─────────────────────────────────────┐  │
│  │  Result Aggregation                                       │  │
│  │  - Combine model predictions                              │  │
│  │  - Weight artifact signals                                │  │
│  │  - Generate explanations                                  │  │
│  │  - Calculate final confidence                             │  │
│  └──────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Frontend (React)

**Location**: `frontend/`

**Components**:
- `App.js`: Main application component
- `ImageUpload.js`: Image upload and detection UI
- `VideoUpload.js`: Video upload and detection UI
- `Results.js`: Results display component

**Features**:
- Drag-and-drop file upload
- Real-time preview
- Results visualization
- Confidence score display
- Detailed explanation rendering

### 2. Backend API (FastAPI)

**Location**: `backend/main.py`

**Endpoints**:
- `POST /detect/image`: Image detection endpoint
- `POST /detect/video`: Video detection endpoint
- `GET /health`: Health check endpoint
- `GET /`: API information endpoint

**Features**:
- File upload handling
- File validation
- Error handling
- CORS support
- Automatic cleanup

### 3. Image Detection Pipeline

**Location**: `backend/detectors/image_detector.py`

**Process Flow**:
1. **Preprocessing**: Normalize and resize image
2. **Model Prediction**: Run through EfficientNet classifier
3. **Artifact Detection**: 
   - Hand artifacts
   - Eye artifacts
   - Lighting inconsistencies
   - Texture anomalies
4. **Metadata Analysis**: Extract and analyze EXIF data
5. **Model Signature Detection**: Identify AI generator signatures
6. **Result Aggregation**: Combine all signals into final prediction

### 4. Video Detection Pipeline

**Location**: `backend/detectors/video_detector.py`

**Process Flow**:
1. **Frame Extraction**: Extract frames at specified FPS
2. **Frame Preprocessing**: Normalize each frame
3. **Model Prediction**: Analyze frames with CNN models
4. **Temporal Analysis**: Check frame-to-frame consistency
5. **Face Consistency**: Track faces across frames
6. **Blinking Pattern**: Detect abnormal blinking
7. **Lip-Sync Analysis**: Check audio-visual synchronization (if audio available)
8. **Result Aggregation**: Combine all signals into final prediction

### 5. ML Models

**Location**: `backend/models/`

**Image Models** (`image_models.py`):
- `SimpleImageClassifier`: EfficientNet-B0 based classifier
- `ImageDetectionModel`: Wrapper for image detection
- Model signature detection methods

**Video Models** (`video_models.py`):
- `TemporalCNN`: 3D CNN for temporal analysis
- `VideoDetectionModel`: Wrapper for video detection
- Blinking and lip-sync analysis methods

### 6. Utility Modules

**Location**: `backend/utils/`

**Preprocessing** (`preprocessing.py`):
- Image normalization
- Video frame extraction
- Face detection

**Metadata** (`metadata.py`):
- EXIF data extraction
- Video metadata extraction
- Anomaly detection

**Artifacts** (`artifacts.py`):
- Hand artifact detection
- Eye artifact detection
- Lighting inconsistency detection
- Texture anomaly detection
- Face consistency analysis

## Data Flow

### Image Detection Flow

```
User Upload → FastAPI → ImageDetector
                           ↓
                    Preprocess Image
                           ↓
              ┌────────────┴────────────┐
              ↓                         ↓
        Model Prediction        Artifact Detection
              ↓                         ↓
        Metadata Analysis    Model Signature Detection
              ↓                         ↓
              └────────────┬────────────┘
                           ↓
                    Aggregate Results
                           ↓
                    Return JSON Response
```

### Video Detection Flow

```
User Upload → FastAPI → VideoDetector
                           ↓
                    Extract Frames
                           ↓
              ┌────────────┴────────────┐
              ↓                         ↓
        Frame Analysis        Temporal Analysis
              ↓                         ↓
        Face Consistency      Blinking Pattern
              ↓                         ↓
        Lip-Sync Analysis     Metadata Analysis
              ↓                         ↓
              └────────────┬────────────┘
                           ↓
                    Aggregate Results
                           ↓
                    Return JSON Response
```

## Configuration

**Location**: `backend/config.py`

**Key Settings**:
- File size limits
- Supported formats
- Processing parameters
- Model device (CPU/GPU)
- Upload directory

## Error Handling

The system includes comprehensive error handling:

1. **File Validation**: Checks file type and size before processing
2. **Processing Errors**: Catches and reports errors during detection
3. **Cleanup**: Automatically removes uploaded files after processing
4. **API Errors**: Returns appropriate HTTP status codes and error messages

## Security Considerations

1. **File Size Limits**: Prevents DoS attacks via large files
2. **File Type Validation**: Only accepts specified formats
3. **Automatic Cleanup**: Removes uploaded files after processing
4. **CORS Configuration**: Configurable CORS settings (currently open for development)

## Performance Optimizations

1. **Frame Sampling**: Extracts frames at 1 FPS for video analysis
2. **Batch Processing**: Can process multiple frames in batches
3. **Model Caching**: Models are loaded once and reused
4. **Async File Handling**: Uses aiofiles for non-blocking I/O

## Scalability Considerations

1. **Stateless Design**: Each request is independent
2. **Modular Architecture**: Easy to add new detection methods
3. **Model Swapping**: Can swap models without code changes
4. **Horizontal Scaling**: Can run multiple instances behind load balancer

## Future Enhancements

See `TODO.md` for detailed improvement tasks. Key areas:

1. **Model Improvements**: Fine-tuning, ensemble methods
2. **Feature Additions**: Audio analysis, advanced artifact detection
3. **Performance**: Model optimization, caching, batch processing
4. **Deployment**: Production configuration, monitoring, logging

