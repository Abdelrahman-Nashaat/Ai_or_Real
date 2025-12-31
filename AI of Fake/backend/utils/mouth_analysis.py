"""Mouth landmark detection and lip-sync analysis utilities."""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import warnings

# Try to import dlib for landmark detection
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    warnings.warn("dlib not available. Mouth landmark detection will use OpenCV fallback.")


# Mouth landmark indices (68-point dlib model)
# Mouth outer: 48-60, Mouth inner: 60-68
MOUTH_OUTER_INDICES = list(range(48, 60))
MOUTH_INNER_INDICES = list(range(60, 68))
MOUTH_ALL_INDICES = list(range(48, 68))


def load_landmark_predictor() -> Optional[object]:
    """
    Load dlib facial landmark predictor.
    
    Returns:
        dlib shape_predictor or None if not available
    """
    if not DLIB_AVAILABLE:
        return None
    
    try:
        # Try to load the 68-point facial landmark model
        # In production, download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
        predictor_path = "shape_predictor_68_face_landmarks.dat"
        try:
            predictor = dlib.shape_predictor(predictor_path)
            return predictor
        except:
            # If file not found, return None (will use fallback)
            return None
    except Exception as e:
        warnings.warn(f"Could not load dlib landmark predictor: {e}")
        return None


def detect_mouth_landmarks_dlib(
    frame: np.ndarray,
    face_bbox: Tuple[int, int, int, int],
    predictor: object
) -> Optional[np.ndarray]:
    """
    Detect mouth landmarks using dlib.
    
    Args:
        frame: Frame array (RGB)
        face_bbox: Face bounding box (x, y, width, height)
        predictor: dlib shape_predictor
    
    Returns:
        Array of mouth landmark coordinates (N, 2) or None
    """
    if predictor is None:
        return None
    
    x, y, w, h = face_bbox
    # Convert to dlib rectangle format
    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
    
    # Convert frame to grayscale for dlib
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    else:
        gray = frame
    
    # Detect landmarks
    shape = predictor(gray, rect)
    
    # Extract mouth landmarks
    mouth_points = []
    for i in MOUTH_ALL_INDICES:
        point = shape.part(i)
        mouth_points.append([point.x, point.y])
    
    return np.array(mouth_points)


def detect_mouth_landmarks_opencv(
    frame: np.ndarray,
    face_bbox: Tuple[int, int, int, int]
) -> Optional[np.ndarray]:
    """
    Fallback mouth landmark detection using OpenCV (simplified).
    
    Args:
        frame: Frame array (RGB)
        face_bbox: Face bounding box (x, y, width, height)
    
    Returns:
        Array of estimated mouth landmark coordinates (N, 2) or None
    """
    x, y, w, h = face_bbox
    
    # Estimate mouth region (typically at 60-70% down the face)
    mouth_y = int(y + h * 0.65)
    mouth_x = int(x + w * 0.25)
    mouth_w = int(w * 0.5)
    mouth_h = int(h * 0.15)
    
    # Create simplified mouth landmarks (8 points: 4 outer corners + 4 inner)
    mouth_points = []
    # Outer mouth corners
    mouth_points.append([mouth_x, mouth_y])
    mouth_points.append([mouth_x + mouth_w // 3, mouth_y])
    mouth_points.append([mouth_x + mouth_w * 2 // 3, mouth_y])
    mouth_points.append([mouth_x + mouth_w, mouth_y])
    # Inner mouth (slightly inside)
    inner_y = mouth_y + mouth_h // 2
    mouth_points.append([mouth_x + mouth_w // 4, inner_y])
    mouth_points.append([mouth_x + mouth_w // 2, inner_y])
    mouth_points.append([mouth_x + mouth_w * 3 // 4, inner_y])
    mouth_points.append([mouth_x + mouth_w, inner_y])
    
    return np.array(mouth_points)


def extract_mouth_features(mouth_landmarks: np.ndarray) -> Dict[str, float]:
    """
    Extract features from mouth landmarks.
    
    Args:
        mouth_landmarks: Array of mouth landmark coordinates (N, 2)
    
    Returns:
        Dictionary with mouth features
    """
    if mouth_landmarks is None or len(mouth_landmarks) == 0:
        return {}
    
    # Calculate mouth width (horizontal distance)
    mouth_width = np.max(mouth_landmarks[:, 0]) - np.min(mouth_landmarks[:, 0])
    
    # Calculate mouth height (vertical distance)
    mouth_height = np.max(mouth_landmarks[:, 1]) - np.min(mouth_landmarks[:, 1])
    
    # Calculate mouth area (using convex hull)
    if len(mouth_landmarks) >= 4:
        hull = cv2.convexHull(mouth_landmarks.astype(np.float32))
        mouth_area = cv2.contourArea(hull)
    else:
        mouth_area = mouth_width * mouth_height
    
    # Calculate mouth aspect ratio (MAR)
    mar = mouth_height / (mouth_width + 1e-6)
    
    # Calculate mouth center
    mouth_center = np.mean(mouth_landmarks, axis=0)
    
    # Calculate mouth opening (distance between top and bottom points)
    top_points = mouth_landmarks[:len(mouth_landmarks)//2]
    bottom_points = mouth_landmarks[len(mouth_landmarks)//2:]
    if len(top_points) > 0 and len(bottom_points) > 0:
        top_center = np.mean(top_points, axis=0)
        bottom_center = np.mean(bottom_points, axis=0)
        mouth_opening = np.linalg.norm(top_center - bottom_center)
    else:
        mouth_opening = mouth_height
    
    return {
        "width": float(mouth_width),
        "height": float(mouth_height),
        "area": float(mouth_area),
        "aspect_ratio": float(mar),
        "opening": float(mouth_opening),
        "center_x": float(mouth_center[0]),
        "center_y": float(mouth_center[1])
    }


def analyze_mouth_motion_consistency(
    frames: List[np.ndarray],
    face_bboxes: Optional[List[Optional[Tuple[int, int, int, int]]]] = None
) -> Dict[str, any]:
    """
    Analyze mouth motion consistency across frames.
    
    Args:
        frames: List of frame arrays (RGB)
        face_bboxes: Optional list of face bounding boxes for each frame
    
    Returns:
        Dictionary with mouth motion analysis including lip_sync_score
    """
    from backend.utils.preprocessing import detect_face_in_frame
    
    if len(frames) < 2:
        return {
            "lip_sync_score": 0.5,
            "mouth_detected": False,
            "motion_consistency": 0.0,
            "anomalies": []
        }
    
    # Load landmark predictor
    predictor = load_landmark_predictor()
    
    # Detect faces if not provided
    if face_bboxes is None:
        face_bboxes = [detect_face_in_frame(frame) for frame in frames]
    
    # Extract mouth landmarks for each frame
    mouth_features_list = []
    valid_frames = []
    
    for i, (frame, face_bbox) in enumerate(zip(frames, face_bboxes)):
        if face_bbox is None:
            continue
        
        # Try dlib first, fallback to OpenCV
        mouth_landmarks = None
        if predictor is not None:
            mouth_landmarks = detect_mouth_landmarks_dlib(frame, face_bbox, predictor)
        
        if mouth_landmarks is None:
            mouth_landmarks = detect_mouth_landmarks_opencv(frame, face_bbox)
        
        if mouth_landmarks is not None:
            features = extract_mouth_features(mouth_landmarks)
            if features:
                mouth_features_list.append(features)
                valid_frames.append(i)
    
    if len(mouth_features_list) < 2:
        return {
            "lip_sync_score": 0.5,
            "mouth_detected": len(mouth_features_list) > 0,
            "motion_consistency": 0.0,
            "anomalies": ["Insufficient mouth detections"]
        }
    
    # Analyze mouth motion patterns
    anomalies = []
    
    # 1. Mouth opening consistency
    openings = [f["opening"] for f in mouth_features_list]
    opening_variance = np.var(openings)
    opening_mean = np.mean(openings)
    opening_cv = np.std(openings) / (opening_mean + 1e-6)  # Coefficient of variation
    
    if opening_cv > 0.5:  # High variation in mouth opening
        anomalies.append("Inconsistent mouth opening detected")
    
    # 2. Mouth movement smoothness
    # Calculate frame-to-frame changes
    mouth_changes = []
    for i in range(len(mouth_features_list) - 1):
        curr = mouth_features_list[i]
        next_f = mouth_features_list[i + 1]
        
        # Calculate change in mouth features
        width_change = abs(next_f["width"] - curr["width"]) / (curr["width"] + 1e-6)
        height_change = abs(next_f["height"] - curr["height"]) / (curr["height"] + 1e-6)
        area_change = abs(next_f["area"] - curr["area"]) / (curr["area"] + 1e-6)
        center_change = np.sqrt(
            (next_f["center_x"] - curr["center_x"])**2 +
            (next_f["center_y"] - curr["center_y"])**2
        ) / (curr["width"] + 1e-6)
        
        total_change = width_change + height_change + area_change + center_change
        mouth_changes.append(total_change)
    
    if mouth_changes:
        change_variance = np.var(mouth_changes)
        avg_change = np.mean(mouth_changes)
        
        # High variance indicates jerky/unnatural motion
        if change_variance > 0.1:
            anomalies.append("Jerky mouth movement detected")
        
        # Very high or very low average change indicates issues
        if avg_change > 0.5:
            anomalies.append("Excessive mouth movement detected")
        elif avg_change < 0.01:
            anomalies.append("Unnaturally static mouth detected")
    
    # 3. Mouth position consistency
    center_xs = [f["center_x"] for f in mouth_features_list]
    center_ys = [f["center_y"] for f in mouth_features_list]
    
    center_x_variance = np.var(center_xs)
    center_y_variance = np.var(center_ys)
    
    # Normalize by average mouth width/height
    avg_width = np.mean([f["width"] for f in mouth_features_list])
    avg_height = np.mean([f["height"] for f in mouth_features_list])
    
    normalized_x_variance = center_x_variance / (avg_width + 1e-6)
    normalized_y_variance = center_y_variance / (avg_height + 1e-6)
    
    if normalized_x_variance > 0.1 or normalized_y_variance > 0.1:
        anomalies.append("Mouth position inconsistency detected")
    
    # 4. Calculate motion consistency score
    # Lower consistency = more likely AI-generated
    motion_consistency = 1.0
    
    # Penalize for high opening variance
    motion_consistency *= (1.0 - min(opening_cv, 0.5))
    
    # Penalize for high change variance
    if mouth_changes:
        change_cv = np.std(mouth_changes) / (np.mean(mouth_changes) + 1e-6)
        motion_consistency *= (1.0 - min(change_cv, 0.5))
    
    # Penalize for position variance
    motion_consistency *= (1.0 - min(normalized_x_variance + normalized_y_variance, 0.5))
    
    motion_consistency = max(0.0, min(1.0, motion_consistency))
    
    # Calculate lip_sync_score
    # 1 = AI-generated (inconsistent motion), 0 = Real (consistent motion)
    lip_sync_score = 1.0 - motion_consistency
    
    return {
        "lip_sync_score": float(lip_sync_score),
        "mouth_detected": True,
        "motion_consistency": float(motion_consistency),
        "opening_variance": float(opening_cv),
        "change_variance": float(np.var(mouth_changes)) if mouth_changes else 0.0,
        "anomalies": anomalies
    }

