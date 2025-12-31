"""Video detection pipeline."""

import numpy as np
from typing import Dict, List
from pathlib import Path

from backend.config import VIDEO_UNCERTAINTY_THRESHOLD
from backend.models.video_models import VideoDetectionModel
from backend.utils.preprocessing import extract_video_frames, preprocess_frame
from backend.utils.metadata import extract_video_metadata
from backend.utils.artifacts import detect_face_consistency
from backend.utils.mouth_analysis import analyze_mouth_motion_consistency
from backend.utils.sample_logger import is_uncertain, log_uncertain_sample


class VideoDetector:
    """
    Main video detection pipeline.
    Combines frame analysis, temporal consistency, and deepfake detection.
    """
    
    def __init__(self, device: str = "cpu"):
        self.model = VideoDetectionModel(device=device)
    
    def detect(self, video_path: str) -> Dict:
        """
        Detect if a video is AI-generated or real.
        
        Args:
            video_path: Path to the video file
        
        Returns:
            Dictionary with classification, confidence, and explanation
        """
        # Extract frames
        frames = extract_video_frames(video_path, fps=1.0, max_frames=30)
        
        if len(frames) < 2:
            return {
                "classification": "Unknown",
                "confidence": 0.0,
                "explanation": {
                    "error": "Insufficient frames extracted from video"
                }
            }
        
        # Preprocess frames
        preprocessed_frames = [preprocess_frame(frame) for frame in frames]
        
        # 1. Model-based prediction (pretrained deepfake model)
        model_score, model_classification = self.model.predict_frames(preprocessed_frames)
        # model_score is normalized [0, 1] where 1 = AI-generated, 0 = Real
        
        # 2. Optical flow temporal analysis
        optical_flow_analysis = self.model.analyze_optical_flow(preprocessed_frames)
        temporal_score = optical_flow_analysis["temporal_score"]
        # temporal_score is normalized [0, 1] where 1 = AI-generated (unnatural motion), 0 = Real (natural motion)
        
        # 3. Temporal consistency analysis (legacy method)
        temporal_analysis = self.model.analyze_temporal_consistency(preprocessed_frames)
        
        # 4. Face consistency
        face_consistency = detect_face_consistency(frames)
        
        # 5. Mouth motion and lip-sync analysis
        mouth_analysis = analyze_mouth_motion_consistency(frames)
        lip_sync_score = mouth_analysis["lip_sync_score"]
        # lip_sync_score is normalized [0, 1] where 1 = AI-generated (inconsistent motion), 0 = Real (consistent motion)
        
        # 6. Blinking pattern
        blinking_analysis = self.model.detect_blinking_pattern(preprocessed_frames)
        
        # 7. Legacy lip-sync analysis (placeholder)
        lip_sync_analysis = self.model.detect_lip_sync(preprocessed_frames, audio_available=False)
        
        # 8. Extract metadata
        metadata = extract_video_metadata(video_path)
        
        # 9. Fuse model_score, temporal_score, and lip_sync_score
        # Weighted combination: 0.5 * model + 0.3 * temporal + 0.2 * lip_sync
        final_score = 0.5 * model_score + 0.3 * temporal_score + 0.2 * lip_sync_score
        final_score = max(0.0, min(1.0, final_score))  # Clamp to [0, 1]
        
        # 10. Final confidence uses fused score
        # The fused score already combines model_score, temporal_score, and lip_sync_score
        # Apply minor adjustments from other signals (reduced weight since we have fused score)
        final_confidence = final_score
        adjustment_factor = 0.02  # Small adjustments for additional signals
        
        # Adjust based on face consistency
        if face_consistency.get("anomalies"):
            if final_confidence > 0.5:
                final_confidence += adjustment_factor
            else:
                final_confidence -= adjustment_factor
        
        # Adjust based on blinking
        if blinking_analysis.get("abnormal"):
            if final_confidence > 0.5:
                final_confidence += adjustment_factor * 0.5
            else:
                final_confidence -= adjustment_factor * 0.5
        
        # Clamp confidence to [0, 1]
        final_confidence = max(0.0, min(1.0, final_confidence))
        
        # Build explanation first (needed for logging)
        temporal_inconsistencies = []
        if temporal_analysis["consistency_score"] < 0.5:
            temporal_inconsistencies.append(
                f"Low temporal consistency (score: {temporal_analysis['consistency_score']:.2f})"
            )
        
        # Add optical flow anomalies
        if optical_flow_analysis.get("motion_anomalies"):
            temporal_inconsistencies.extend(optical_flow_analysis["motion_anomalies"])
        
        explanation = {
            "temporal_inconsistencies": temporal_inconsistencies if temporal_inconsistencies else ["No significant temporal inconsistencies"],
            "optical_flow_analysis": {
                "temporal_score": float(temporal_score),
                "flow_magnitude_mean": float(optical_flow_analysis.get("flow_magnitude_mean", 0.0)),
                "flow_consistency": float(optical_flow_analysis.get("flow_consistency", 0.0)),
                "motion_anomalies": optical_flow_analysis.get("motion_anomalies", [])
            },
            "mouth_motion_analysis": {
                "lip_sync_score": float(lip_sync_score),
                "mouth_detected": mouth_analysis.get("mouth_detected", False),
                "motion_consistency": float(mouth_analysis.get("motion_consistency", 0.0)),
                "opening_variance": float(mouth_analysis.get("opening_variance", 0.0)),
                "anomalies": mouth_analysis.get("anomalies", [])
            },
            "face_consistency": "Low" if face_consistency.get("consistency_score", 1.0) < 0.5 else "High",
            "face_consistency_score": float(face_consistency.get("consistency_score", 1.0)),
            "face_anomalies": face_consistency.get("anomalies", []),
            "blinking_pattern": "Abnormal" if blinking_analysis.get("abnormal") else "Normal",
            "blink_rate": blinking_analysis.get("blink_rate", 0.0),
            "legacy_lip_sync": "Mismatch detected" if lip_sync_analysis.get("mismatch_detected") else "No mismatch detected",
            "legacy_lip_sync_note": lip_sync_analysis.get("note", ""),
            "metadata": {
                "anomalies": metadata.get("anomalies", [])
            },
            "signals": [
                f"Deepfake model score: {model_score:.3f} ({model_classification})",
                f"Optical flow temporal score: {temporal_score:.3f}",
                f"Mouth motion lip_sync score: {lip_sync_score:.3f}",
                f"Fused score: {final_score:.3f} (0.5×model + 0.3×temporal + 0.2×lip_sync)",
                f"Legacy temporal consistency: {temporal_analysis['consistency_score']:.2f}"
            ]
        }
        
        # Determine final classification
        # Check if uncertain (low confidence)
        if is_uncertain(final_confidence, VIDEO_UNCERTAINTY_THRESHOLD):
            final_classification = "Uncertain"
            # Log sample for retraining
            log_uncertain_sample(
                file_path=Path(video_path),
                file_type="video",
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

