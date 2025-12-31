"""Image and video preprocessing utilities."""

import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional
import imageio


def preprocess_image(image_path: str, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocess an image for model input.
    
    Args:
        image_path: Path to the image file
        target_size: Target size (width, height)
    
    Returns:
        Preprocessed image array
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    return img


def extract_video_frames(
    video_path: str, 
    fps: float = 1.0,
    max_frames: Optional[int] = None
) -> List[np.ndarray]:
    """
    Extract frames from a video at specified FPS.
    
    Args:
        video_path: Path to the video file
        fps: Frames per second to extract
        max_frames: Maximum number of frames to extract
    
    Returns:
        List of frame arrays
    """
    frames = []
    reader = imageio.get_reader(video_path, 'ffmpeg')
    
    # Get video metadata
    meta = reader.get_meta_data()
    video_fps = meta.get('fps', 30)
    frame_interval = int(video_fps / fps)
    
    frame_count = 0
    for i, frame in enumerate(reader):
        if i % frame_interval == 0:
            # Convert to RGB if needed
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frames.append(frame)
                frame_count += 1
                if max_frames and frame_count >= max_frames:
                    break
    
    reader.close()
    return frames


def preprocess_frame(frame: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Preprocess a single video frame.
    
    Args:
        frame: Frame array
        target_size: Target size (width, height)
    
    Returns:
        Preprocessed frame array
    """
    # Resize
    frame = cv2.resize(frame, target_size)
    
    # Normalize to [0, 1]
    frame = frame.astype(np.float32) / 255.0
    
    return frame


def detect_face_in_frame(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Detect face bounding box in a frame.
    
    Args:
        frame: Frame array
    
    Returns:
        Bounding box (x, y, width, height) or None
    """
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if len(frame.shape) == 3 else frame
    
    # Load face cascade (simplified - in production, use dlib or MTCNN)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        # Return the largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        return tuple(largest_face)
    
    return None

