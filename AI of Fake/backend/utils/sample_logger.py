"""Utility for logging uncertain samples for retraining."""

import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import hashlib


def calculate_file_hash(file_path: Path) -> str:
    """
    Calculate SHA256 hash of a file.
    
    Args:
        file_path: Path to the file
    
    Returns:
        Hexadecimal hash string
    """
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def log_uncertain_sample(
    file_path: Path,
    file_type: str,  # "image" or "video"
    confidence: float,
    classification: str,
    explanation: Dict,
    metadata: Optional[Dict] = None
) -> Optional[Path]:
    """
    Log an uncertain sample for retraining.
    
    Args:
        file_path: Path to the original file
        file_type: Type of file ("image" or "video")
        confidence: Confidence score
        classification: Classification result
        explanation: Explanation dictionary
        metadata: Optional metadata dictionary
    
    Returns:
        Path to the logged sample file, or None if logging failed
    """
    from backend.config import (
        RETRAINING_IMAGES_DIR,
        RETRAINING_VIDEOS_DIR,
        RETRAINING_SAMPLES_DIR
    )
    
    if not file_path.exists():
        return None
    
    # Determine target directory
    if file_type == "image":
        target_dir = RETRAINING_IMAGES_DIR
    elif file_type == "video":
        target_dir = RETRAINING_VIDEOS_DIR
    else:
        return None
    
    try:
        # Calculate file hash for unique naming
        file_hash = calculate_file_hash(file_path)
        file_extension = file_path.suffix
        
        # Create unique filename: timestamp_hash.ext
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_filename = f"{timestamp}_{file_hash[:8]}{file_extension}"
        target_file_path = target_dir / new_filename
        
        # Copy file to retraining samples directory
        shutil.copy2(file_path, target_file_path)
        
        # Create metadata JSON file
        metadata_file = target_dir / f"{timestamp}_{file_hash[:8]}_metadata.json"
        sample_metadata = {
            "original_path": str(file_path),
            "file_type": file_type,
            "confidence": float(confidence),
            "classification": classification,
            "timestamp": timestamp,
            "file_hash": file_hash,
            "explanation": explanation,
            "metadata": metadata or {}
        }
        
        with open(metadata_file, 'w') as f:
            json.dump(sample_metadata, f, indent=2)
        
        # Update index file
        index_file = RETRAINING_SAMPLES_DIR / f"{file_type}_index.json"
        update_index(index_file, {
            "file_path": str(target_file_path),
            "metadata_file": str(metadata_file),
            "confidence": float(confidence),
            "classification": classification,
            "timestamp": timestamp
        })
        
        return target_file_path
    
    except Exception as e:
        print(f"Error logging uncertain sample: {e}")
        return None


def update_index(index_file: Path, entry: Dict):
    """
    Update the index file with a new entry.
    
    Args:
        index_file: Path to the index JSON file
        entry: Entry dictionary to add
    """
    try:
        if index_file.exists():
            with open(index_file, 'r') as f:
                index = json.load(f)
        else:
            index = {"entries": []}
        
        index["entries"].append(entry)
        index["last_updated"] = datetime.now().isoformat()
        
        with open(index_file, 'w') as f:
            json.dump(index, f, indent=2)
    
    except Exception as e:
        print(f"Error updating index: {e}")


def is_uncertain(confidence: float, threshold: float) -> bool:
    """
    Check if a prediction is uncertain based on confidence.
    
    Args:
        confidence: Confidence score [0, 1]
        threshold: Uncertainty threshold
    
    Returns:
        True if uncertain, False otherwise
    """
    # Uncertain if confidence is too close to 0.5 (ambiguous)
    # or if it's below the threshold
    distance_from_center = abs(confidence - 0.5)
    return distance_from_center < threshold or confidence < threshold or confidence > (1.0 - threshold)

