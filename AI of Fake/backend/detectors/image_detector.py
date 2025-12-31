"""Image detection pipeline."""

import numpy as np
from typing import Dict, List
from pathlib import Path

from backend.config import IMAGE_UNCERTAINTY_THRESHOLD
from backend.models.image_models import ImageDetectionModel
from backend.utils.preprocessing import preprocess_image
from backend.utils.metadata import extract_image_metadata
from backend.utils.artifacts import (
    detect_hand_artifacts,
    detect_eye_artifacts,
    detect_lighting_inconsistencies,
    detect_texture_anomalies
)
from backend.utils.sample_logger import is_uncertain, log_uncertain_sample


class ImageDetector:
    """
    Main image detection pipeline.
    Combines multiple detection methods for comprehensive analysis.
    """
    
    def __init__(self, device: str = "cpu"):
        self.model = ImageDetectionModel(device=device)
    
    def detect(self, image_path: str) -> Dict:
        """
        Detect if an image is AI-generated or real.
        
        Args:
            image_path: Path to the image file
        
        Returns:
            Dictionary with classification, confidence, and explanation
        """
        # Preprocess image
        image = preprocess_image(image_path)
        
        # 1. Model-based prediction
        model_confidence, model_classification = self.model.predict(image)
        
        # 2. Detect artifacts
        artifacts = []
        artifacts.extend(detect_hand_artifacts(image))
        artifacts.extend(detect_eye_artifacts(image))
        artifacts.extend(detect_lighting_inconsistencies(image))
        artifacts.extend(detect_texture_anomalies(image))
        
        # 3. Extract metadata
        metadata = extract_image_metadata(image_path)
        
        # 4. Detect model signatures
        model_signatures = self.model.detect_model_signatures(image)
        
        # 5. Aggregate results
        # Calculate final confidence based on multiple signals
        base_confidence = model_confidence
        
        # Adjust confidence based on artifacts
        artifact_penalty = min(len(artifacts) * 0.1, 0.3)  # Max 30% penalty
        if artifacts:
            if model_classification == "AI-generated":
                base_confidence += artifact_penalty
            else:
                base_confidence -= artifact_penalty
        
        # Adjust based on metadata
        if metadata.get("anomalies"):
            metadata_penalty = min(len(metadata["anomalies"]) * 0.05, 0.2)
            if model_classification == "AI-generated":
                base_confidence += metadata_penalty
            else:
                base_confidence -= metadata_penalty
        
        # Clamp confidence to [0, 1]
        final_confidence = max(0.0, min(1.0, base_confidence))
        
        # Build explanation first (needed for logging)
        explanation = {
            "artifacts": artifacts if artifacts else ["No significant artifacts detected"],
            "metadata": {
                "has_exif": metadata.get("has_exif", False),
                "anomalies": metadata.get("anomalies", [])
            },
            "signals": model_signatures if model_signatures else ["No specific model signatures detected"],
            "model_prediction": {
                "classification": model_classification,
                "confidence": float(model_confidence)
            }
        }
        
        # Determine final classification
        # Check if uncertain (low confidence)
        if is_uncertain(final_confidence, IMAGE_UNCERTAINTY_THRESHOLD):
            final_classification = "Uncertain"
            # Log sample for retraining
            log_uncertain_sample(
                file_path=Path(image_path),
                file_type="image",
                confidence=final_confidence,
                classification=final_classification,
                explanation=explanation,
                metadata=metadata
            )
        else:
            final_classification = "AI-generated" if final_confidence > 0.5 else "Real"
        
        return {
            "classification": final_classification,
            "confidence": float(final_confidence),
            "explanation": explanation
        }

