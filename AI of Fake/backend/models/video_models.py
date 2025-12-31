"""Video detection models for deepfake detection."""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List, Tuple, Dict
import numpy as np
from pathlib import Path
import warnings
import cv2


class TemporalCNN(nn.Module):
    """
    CNN for temporal consistency analysis in videos.
    """
    
    def __init__(self, num_classes: int = 2):
        super(TemporalCNN, self).__init__()
        
        # Use 3D CNN for temporal analysis
        self.conv3d_layers = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x shape: (batch, channels, depth, height, width)
        x = self.conv3d_layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class DeepfakeXceptionNet(nn.Module):
    """
    XceptionNet-based deepfake detection model.
    Architecture commonly used for FaceForensics++ deepfake detection.
    """
    
    def __init__(self, num_classes: int = 2):
        super(DeepfakeXceptionNet, self).__init__()
        
        # Use XceptionNet as backbone (pretrained on ImageNet)
        # XceptionNet is commonly used for deepfake detection
        use_efficientnet = False
        try:
            # Try new torchvision API (weights parameter)
            try:
                self.backbone = models.xception(weights=models.Xception_Weights.IMAGENET1K_V1)
            except (AttributeError, TypeError):
                # Fallback to old API (pretrained parameter)
                self.backbone = models.xception(pretrained=True)
        except Exception:
            # Fallback if xception not available
            try:
                self.backbone = models.xception(pretrained=False)
            except Exception:
                # If XceptionNet is not available, use EfficientNet as fallback
                warnings.warn("XceptionNet not available, using EfficientNet-B0 as fallback")
                self.backbone = models.efficientnet_b0(pretrained=True)
                use_efficientnet = True
        
        # Replace classifier for binary classification (Real vs Deepfake)
        if use_efficientnet:
            # EfficientNet uses different classifier structure
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, num_classes)
            )
        else:
            # XceptionNet uses fc layer
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, num_classes)
            )
    
    def forward(self, x):
        return self.backbone(x)


class VideoDetectionModel:
    """
    Wrapper class for video detection model.
    Handles frame sequence analysis and deepfake detection.
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.temporal_model = None
        self.frame_model = None
        self.load_models()
    
    def load_models(self):
        """Load detection models."""
        # Temporal model for frame sequence analysis
        self.temporal_model = TemporalCNN()
        self.temporal_model.eval()
        self.temporal_model.to(self.device)
        
        # Frame-level model: XceptionNet for deepfake detection
        self.frame_model = DeepfakeXceptionNet(num_classes=2)
        self.frame_model.eval()
        self.frame_model.to(self.device)
        
        # Try to load pretrained deepfake weights if available
        self._load_pretrained_weights()
    
    def _load_pretrained_weights(self):
        """Load pretrained deepfake detection weights if available."""
        from backend.config import MODELS_DIR
        
        # Check for pretrained model weights
        model_path = MODELS_DIR / "deepfake_xception.pth"
        
        if model_path.exists():
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.frame_model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.frame_model.load_state_dict(checkpoint)
                print(f"Loaded pretrained deepfake model from {model_path}")
            except Exception as e:
                warnings.warn(f"Could not load pretrained weights: {e}. Using ImageNet pretrained XceptionNet.")
        else:
            # Use ImageNet pretrained XceptionNet as base
            # In production, fine-tune this on FaceForensics++ dataset
            warnings.warn(
                f"Pretrained deepfake model not found at {model_path}. "
                "Using ImageNet pretrained XceptionNet. "
                "For better accuracy, fine-tune on FaceForensics++ dataset."
            )
    
    def predict_frames(self, frames: List[np.ndarray]) -> Tuple[float, str]:
        """
        Predict if video frames contain deepfake content using pretrained XceptionNet.
        Performs frame sampling and returns normalized score.
        
        Args:
            frames: List of preprocessed frame arrays (normalized 0-1, RGB)
        
        Returns:
            Tuple of (model_score, classification)
            model_score: Normalized score between 0 and 1 (1 = AI-generated, 0 = Real)
        """
        if len(frames) < 2:
            return 0.5, "Insufficient frames for analysis"
        
        # Sample frames (use up to 16 frames for efficiency)
        # Sample evenly across the video
        num_frames = min(len(frames), 16)
        if len(frames) > num_frames:
            step = len(frames) // num_frames
            sampled_frames = frames[::step][:num_frames]
        else:
            sampled_frames = frames
        
        # Process frames in batches for efficiency
        batch_size = 4
        frame_scores = []
        
        for i in range(0, len(sampled_frames), batch_size):
            batch_frames = sampled_frames[i:i+batch_size]
            batch_tensors = []
            
            for frame in batch_frames:
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    # Convert from (H, W, C) normalized [0,1] to (C, H, W) tensor
                    # XceptionNet expects ImageNet normalization
                    frame_tensor = torch.FloatTensor(np.transpose(frame, (2, 0, 1))).unsqueeze(0)
                    
                    # Normalize for ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    frame_tensor = (frame_tensor - mean) / std
                    
                    batch_tensors.append(frame_tensor)
            
            if not batch_tensors:
                continue
            
            # Stack into batch
            batch = torch.cat(batch_tensors, dim=0).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.frame_model(batch)
                probabilities = torch.softmax(outputs, dim=1)
                # Class 1 = AI-generated/Deepfake, Class 0 = Real
                deepfake_probs = probabilities[:, 1].cpu().numpy()
                frame_scores.extend(deepfake_probs.tolist())
        
        if not frame_scores:
            return 0.5, "Insufficient valid frames for analysis"
        
        # Average frame predictions to get video-level score
        # Normalize to [0, 1] range (already normalized from softmax)
        model_score = float(np.mean(frame_scores))
        
        # Classification based on threshold
        classification = "AI-generated" if model_score > 0.5 else "Real"
        
        return model_score, classification
    
    def analyze_temporal_consistency(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze temporal consistency across frames using simple pixel differences.
        
        Args:
            frames: List of preprocessed frame arrays
        
        Returns:
            Dictionary with consistency metrics
        """
        if len(frames) < 2:
            return {"consistency_score": 0.0}
        
        # Calculate frame-to-frame differences
        differences = []
        for i in range(len(frames) - 1):
            diff = np.mean(np.abs(frames[i] - frames[i+1]))
            differences.append(diff)
        
        # High variance in differences indicates inconsistency
        diff_variance = np.var(differences)
        avg_diff = np.mean(differences)
        
        # Consistency score (lower variance = more consistent)
        consistency_score = 1.0 / (1.0 + diff_variance * 10)
        
        return {
            "consistency_score": float(consistency_score),
            "avg_frame_diff": float(avg_diff),
            "diff_variance": float(diff_variance)
        }
    
    def analyze_optical_flow(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze temporal consistency using optical flow to detect unnatural motion patterns.
        
        Args:
            frames: List of preprocessed frame arrays (normalized 0-1, RGB)
        
        Returns:
            Dictionary with optical flow analysis including temporal_score [0, 1]
            temporal_score: 1 = AI-generated (unnatural motion), 0 = Real (natural motion)
        """
        if len(frames) < 2:
            return {
                "temporal_score": 0.5,
                "flow_magnitude_mean": 0.0,
                "flow_magnitude_std": 0.0,
                "flow_consistency": 0.0,
                "motion_anomalies": []
            }
        
        # Convert frames to grayscale and scale to 0-255 for optical flow
        gray_frames = []
        for frame in frames:
            if len(frame.shape) == 3:
                # Convert RGB to grayscale
                gray = cv2.cvtColor((frame * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            else:
                gray = (frame * 255).astype(np.uint8)
            gray_frames.append(gray)
        
        # Compute optical flow between consecutive frames
        flow_magnitudes = []
        flow_directions = []
        flow_vectors = []
        
        for i in range(len(gray_frames) - 1):
            prev_frame = gray_frames[i]
            next_frame = gray_frames[i + 1]
            
            # Compute Farneback optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_frame, next_frame,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
            
            # Extract magnitude and angle
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            flow_magnitudes.append(magnitude)
            flow_directions.append(angle)
            flow_vectors.append(flow)
        
        if not flow_magnitudes:
            return {
                "temporal_score": 0.5,
                "flow_magnitude_mean": 0.0,
                "flow_magnitude_std": 0.0,
                "flow_consistency": 0.0,
                "motion_anomalies": []
            }
        
        # Analyze motion patterns
        # 1. Magnitude consistency (unnatural motion has inconsistent magnitudes)
        magnitude_means = [np.mean(mag) for mag in flow_magnitudes]
        magnitude_stds = [np.std(mag) for mag in flow_magnitudes]
        
        avg_magnitude = np.mean(magnitude_means)
        magnitude_variance = np.var(magnitude_means)
        magnitude_std_variance = np.var(magnitude_stds)
        
        # 2. Direction consistency (unnatural motion has inconsistent directions)
        direction_consistencies = []
        for i in range(len(flow_directions) - 1):
            # Compare direction histograms between consecutive flows
            hist1, _ = np.histogram(flow_directions[i], bins=36, range=(0, 2*np.pi))
            hist2, _ = np.histogram(flow_directions[i+1], bins=36, range=(0, 2*np.pi))
            # Normalize histograms
            hist1 = hist1 / (np.sum(hist1) + 1e-6)
            hist2 = hist2 / (np.sum(hist2) + 1e-6)
            # Cosine similarity
            similarity = np.dot(hist1, hist2) / (np.linalg.norm(hist1) * np.linalg.norm(hist2) + 1e-6)
            direction_consistencies.append(similarity)
        
        avg_direction_consistency = np.mean(direction_consistencies) if direction_consistencies else 0.5
        
        # 3. Detect sudden motion jumps (unnatural)
        motion_jumps = []
        for i in range(len(magnitude_means) - 1):
            jump = abs(magnitude_means[i+1] - magnitude_means[i])
            motion_jumps.append(jump)
        
        avg_jump = np.mean(motion_jumps) if motion_jumps else 0.0
        jump_variance = np.var(motion_jumps) if motion_jumps else 0.0
        
        # 4. Detect static regions with sudden motion (common in deepfakes)
        static_motion_anomalies = 0
        for mag in flow_magnitudes:
            # Find regions with very low motion
            static_mask = mag < np.percentile(mag, 10)
            if np.sum(static_mask) > 0:
                # Check if static regions have high variance (unnatural)
                static_region_variance = np.var(mag[static_mask])
                if static_region_variance > np.percentile([np.var(m) for m in flow_magnitudes], 75):
                    static_motion_anomalies += 1
        
        # Calculate temporal_score
        # Higher score = more unnatural motion = more likely AI-generated
        anomalies = []
        
        # Magnitude inconsistency contributes to score
        magnitude_inconsistency = min(magnitude_variance / (avg_magnitude + 1e-6), 1.0)
        if magnitude_inconsistency > 0.3:
            anomalies.append("Inconsistent motion magnitude detected")
        
        # Direction inconsistency
        direction_inconsistency = 1.0 - avg_direction_consistency
        if direction_inconsistency > 0.4:
            anomalies.append("Inconsistent motion direction detected")
        
        # Motion jumps
        if avg_jump > 5.0 or jump_variance > 10.0:
            anomalies.append("Sudden motion jumps detected")
        
        # Static region anomalies
        if static_motion_anomalies > len(flow_magnitudes) * 0.3:
            anomalies.append("Unnatural static region motion detected")
        
        # Combine signals into temporal_score
        # Weight different factors
        temporal_score = (
            0.3 * min(magnitude_inconsistency, 1.0) +
            0.3 * direction_inconsistency +
            0.2 * min(avg_jump / 10.0, 1.0) +
            0.2 * min(static_motion_anomalies / len(flow_magnitudes), 1.0)
        )
        
        # Normalize to [0, 1]
        temporal_score = max(0.0, min(1.0, temporal_score))
        
        return {
            "temporal_score": float(temporal_score),
            "flow_magnitude_mean": float(avg_magnitude),
            "flow_magnitude_std": float(np.mean(magnitude_stds)),
            "flow_consistency": float(avg_direction_consistency),
            "motion_anomalies": anomalies
        }
    
    def detect_blinking_pattern(self, frames: List[np.ndarray]) -> Dict[str, any]:
        """
        Detect abnormal blinking patterns (common deepfake artifact).
        
        Args:
            frames: List of preprocessed frame arrays
        
        Returns:
            Dictionary with blinking analysis
        """
        # Simplified blinking detection
        # In production, use face landmark detection (dlib, MediaPipe)
        
        results = {
            "blinking_detected": False,
            "blink_rate": 0.0,
            "abnormal": False
        }
        
        # This is a placeholder - real implementation would use eye landmark detection
        # For now, return default values
        results["blinking_detected"] = True
        results["blink_rate"] = 0.2  # Blinks per second (placeholder)
        
        # Normal blink rate is 15-20 blinks per minute (0.25-0.33 per second)
        if results["blink_rate"] < 0.1 or results["blink_rate"] > 0.5:
            results["abnormal"] = True
        
        return results
    
    def detect_lip_sync(self, frames: List[np.ndarray], audio_available: bool = False) -> Dict[str, any]:
        """
        Detect lip-sync issues (requires audio for full analysis).
        
        Args:
            frames: List of preprocessed frame arrays
            audio_available: Whether audio is available for analysis
        
        Returns:
            Dictionary with lip-sync analysis
        """
        results = {
            "lip_sync_score": 0.5,
            "mismatch_detected": False,
            "note": "Audio analysis not implemented"
        }
        
        if not audio_available:
            # Without audio, we can only check for visual inconsistencies
            # Look for mouth movement patterns
            mouth_movements = []
            
            # Placeholder - would use face landmark detection
            # For now, return default
            results["note"] = "Audio required for accurate lip-sync analysis"
            return results
        
        # If audio is available, implement audio-visual synchronization analysis
        # This would involve:
        # 1. Extract audio features (MFCC, spectrogram)
        # 2. Detect mouth movements in frames
        # 3. Compare timing of audio phonemes with mouth shapes
        
        return results

