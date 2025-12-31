"""Artifact detection utilities for images and videos."""

import cv2
import numpy as np
from typing import List, Dict, Tuple
import scipy.ndimage as ndimage
from scipy import signal


def detect_hand_artifacts(image: np.ndarray) -> List[str]:
    """
    Detect common hand-related artifacts in AI-generated images.
    
    Args:
        image: Image array (RGB, normalized 0-1)
    
    Returns:
        List of detected artifacts
    """
    artifacts = []
    
    # Convert to grayscale for analysis
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # Detect edges
    edges = cv2.Canny(gray, 50, 150)
    
    # Look for unusual edge patterns (common in AI hand generation)
    edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
    
    # Check for finger count anomalies (simplified heuristic)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Look for unusual contour patterns
    if len(contours) > 50:  # Too many small fragments might indicate artifacts
        artifacts.append("Unusual edge fragmentation (possible hand artifacts)")
    
    return artifacts


def detect_eye_artifacts(image: np.ndarray) -> List[str]:
    """
    Detect eye-related artifacts in AI-generated images.
    
    Args:
        image: Image array (RGB, normalized 0-1)
    
    Returns:
        List of detected artifacts
    """
    artifacts = []
    
    # Convert to grayscale
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # Use Haar cascade for eye detection
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(eyes) > 0:
        for (x, y, w, h) in eyes:
            eye_roi = gray[y:y+h, x:x+w]
            
            # Check for unusual symmetry
            left_half = eye_roi[:, :w//2]
            right_half = eye_roi[:, w//2:]
            
            if left_half.size > 0 and right_half.size > 0:
                # Resize for comparison
                right_half_resized = cv2.resize(right_half, (left_half.shape[1], left_half.shape[0]))
                diff = np.abs(left_half.astype(float) - right_half_resized.astype(float))
                asymmetry = np.mean(diff)
                
                if asymmetry < 5:  # Too symmetric (unnatural)
                    artifacts.append("Unusually symmetric eye structure")
    
    return artifacts


def detect_lighting_inconsistencies(image: np.ndarray) -> List[str]:
    """
    Detect lighting and reflection inconsistencies.
    
    Args:
        image: Image array (RGB, normalized 0-1)
    
    Returns:
        List of detected inconsistencies
    """
    inconsistencies = []
    
    # Convert to LAB color space for better lighting analysis
    lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]
    
    # Calculate lighting gradient
    grad_x = cv2.Sobel(l_channel, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(l_channel, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    
    # Check for abrupt lighting changes
    gradient_std = np.std(gradient_magnitude)
    if gradient_std > 30:  # High variance might indicate inconsistencies
        inconsistencies.append("Abrupt lighting changes detected")
    
    # Check for reflection inconsistencies
    # Look for specular highlights that don't match lighting direction
    highlights = l_channel > 200
    if np.sum(highlights) > 0:
        highlight_regions = ndimage.label(highlights)[0]
        num_regions = len(np.unique(highlight_regions)) - 1
        
        if num_regions > 10:  # Too many small highlight regions
            inconsistencies.append("Unusual reflection patterns")
    
    return inconsistencies


def detect_texture_anomalies(image: np.ndarray) -> List[str]:
    """
    Detect texture anomalies that might indicate AI generation.
    
    Args:
        image: Image array (RGB, normalized 0-1)
    
    Returns:
        List of detected anomalies
    """
    anomalies = []
    
    # Convert to grayscale
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # Calculate local binary pattern (LBP) for texture analysis
    # Simplified version - check for unusual texture patterns
    kernel = np.array([[-1, -1, -1],
                       [-1,  8, -1],
                       [-1, -1, -1]])
    
    texture_response = cv2.filter2D(gray, cv2.CV_64F, kernel)
    texture_variance = np.var(texture_response)
    
    # Very low or very high texture variance might indicate issues
    if texture_variance < 100:
        anomalies.append("Unusually smooth textures (possible AI generation)")
    elif texture_variance > 5000:
        anomalies.append("Unusually noisy textures (possible compression artifacts or AI generation)")
    
    return anomalies


def detect_face_consistency(frames: List[np.ndarray]) -> Dict[str, any]:
    """
    Detect face consistency across video frames.
    
    Args:
        frames: List of frame arrays
    
    Returns:
        Dictionary with consistency metrics
    """
    from backend.utils.preprocessing import detect_face_in_frame
    
    results = {
        "face_detected": False,
        "consistency_score": 0.0,
        "anomalies": []
    }
    
    face_positions = []
    face_sizes = []
    
    for frame in frames:
        face_bbox = detect_face_in_frame(frame)
        if face_bbox:
            results["face_detected"] = True
            x, y, w, h = face_bbox
            face_positions.append((x + w/2, y + h/2))  # Center point
            face_sizes.append(w * h)  # Area
    
    if len(face_positions) < 2:
        if results["face_detected"]:
            results["anomalies"].append("Face detected but inconsistent across frames")
        return results
    
    # Calculate position variance
    positions = np.array(face_positions)
    position_variance = np.var(positions, axis=0)
    avg_variance = np.mean(position_variance)
    
    # Calculate size variance
    sizes = np.array(face_sizes)
    size_variance = np.var(sizes)
    size_cv = np.std(sizes) / (np.mean(sizes) + 1e-6)  # Coefficient of variation
    
    # High variance indicates inconsistency
    if avg_variance > 1000:  # Threshold for position variance
        results["anomalies"].append("Face position varies significantly across frames")
    
    if size_cv > 0.3:  # More than 30% variation in size
        results["anomalies"].append("Face size varies significantly across frames")
    
    # Calculate consistency score (0-1, higher is more consistent)
    position_consistency = 1.0 / (1.0 + avg_variance / 1000.0)
    size_consistency = 1.0 / (1.0 + size_cv)
    results["consistency_score"] = (position_consistency + size_consistency) / 2.0
    
    return results

