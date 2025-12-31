"""FastAPI application for AI vs Real detection."""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Optional
import os
import aiofiles
from pathlib import Path

from backend.config import (
    UPLOAD_DIR,
    MAX_IMAGE_SIZE,
    MAX_VIDEO_SIZE,
    SUPPORTED_IMAGE_FORMATS,
    SUPPORTED_VIDEO_FORMATS,
    DEVICE
)
from backend.detectors.image_detector import ImageDetector
from backend.detectors.video_detector import VideoDetector

app = FastAPI(
    title="AI vs Real Detection API",
    description="Detect whether images or videos are AI-generated or real",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detectors
image_detector = ImageDetector(device=DEVICE)
video_detector = VideoDetector(device=DEVICE)


def validate_file(file: UploadFile, max_size: int, supported_formats: list) -> tuple[bool, Optional[str]]:
    """Validate uploaded file."""
    # Check file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in supported_formats:
        return False, f"Unsupported file format. Supported formats: {', '.join(supported_formats)}"
    
    return True, None


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI vs Real Detection API",
        "version": "1.0.0",
        "endpoints": {
            "image": "/detect/image",
            "video": "/detect/video"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Detect if an uploaded image is AI-generated or real.
    
    Args:
        file: Image file (jpg, jpeg, png, webp)
    
    Returns:
        JSON response with classification, confidence, and explanation
    """
    # Validate file
    is_valid, error = validate_file(file, MAX_IMAGE_SIZE, SUPPORTED_IMAGE_FORMATS)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)
    
    # Save uploaded file
    file_path = UPLOAD_DIR / file.filename
    try:
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            
            # Check file size
            if len(content) > MAX_IMAGE_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Maximum size: {MAX_IMAGE_SIZE / 1024 / 1024}MB"
                )
            
            await f.write(content)
        
        # Run detection
        result = image_detector.detect(str(file_path))
        
        # Clean up
        if file_path.exists():
            os.remove(file_path)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            os.remove(file_path)
        
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """
    Detect if an uploaded video is AI-generated or real.
    
    Args:
        file: Video file (mp4, avi, mov, mkv)
    
    Returns:
        JSON response with classification, confidence, and explanation
    """
    # Validate file
    is_valid, error = validate_file(file, MAX_VIDEO_SIZE, SUPPORTED_VIDEO_FORMATS)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error)
    
    # Save uploaded file
    file_path = UPLOAD_DIR / file.filename
    try:
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            
            # Check file size
            if len(content) > MAX_VIDEO_SIZE:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Maximum size: {MAX_VIDEO_SIZE / 1024 / 1024}MB"
                )
            
            await f.write(content)
        
        # Run detection
        result = video_detector.detect(str(file_path))
        
        # Clean up
        if file_path.exists():
            os.remove(file_path)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            os.remove(file_path)
        
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

