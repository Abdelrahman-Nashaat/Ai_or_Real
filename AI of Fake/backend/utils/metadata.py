"""Metadata extraction utilities for images and videos."""

import exifread
from PIL import Image
from typing import Dict, Optional, Any
import os


def extract_image_metadata(image_path: str) -> Dict[str, Any]:
    """
    Extract metadata from an image file.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        Dictionary containing metadata information
    """
    metadata = {
        "has_exif": False,
        "exif_data": {},
        "file_size": os.path.getsize(image_path),
        "format": None,
        "dimensions": None,
        "color_mode": None,
        "anomalies": []
    }
    
    try:
        # Open with PIL to get basic info
        with Image.open(image_path) as img:
            metadata["format"] = img.format
            metadata["dimensions"] = img.size
            metadata["color_mode"] = img.mode
        
        # Extract EXIF data
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)
            
            if tags:
                metadata["has_exif"] = True
                for tag in tags.keys():
                    if tag not in ['JPEGThumbnail', 'TIFFThumbnail', 'Filename', 'EXIF MakerNote']:
                        metadata["exif_data"][tag] = str(tags[tag])
        
        # Check for anomalies
        if not metadata["has_exif"]:
            metadata["anomalies"].append("No EXIF data found (common in AI-generated images)")
        
        # Check for suspicious EXIF patterns
        if metadata["has_exif"]:
            suspicious_fields = ["Software", "Artist", "Copyright"]
            for field in suspicious_fields:
                if field in metadata["exif_data"]:
                    value = metadata["exif_data"][field].lower()
                    if any(keyword in value for keyword in ["stable diffusion", "midjourney", "dall", "ai", "generated"]):
                        metadata["anomalies"].append(f"Suspicious {field} field: {metadata['exif_data'][field]}")
    
    except Exception as e:
        metadata["error"] = str(e)
    
    return metadata


def extract_video_metadata(video_path: str) -> Dict[str, Any]:
    """
    Extract metadata from a video file.
    
    Args:
        video_path: Path to the video file
    
    Returns:
        Dictionary containing metadata information
    """
    import imageio
    
    metadata = {
        "file_size": os.path.getsize(video_path),
        "format": None,
        "duration": None,
        "fps": None,
        "resolution": None,
        "codec": None,
        "anomalies": []
    }
    
    try:
        reader = imageio.get_reader(video_path, 'ffmpeg')
        meta = reader.get_meta_data()
        
        metadata["format"] = meta.get("codec", "unknown")
        metadata["fps"] = meta.get("fps", None)
        metadata["duration"] = meta.get("duration", None)
        metadata["resolution"] = (meta.get("size", [0, 0])[0], meta.get("size", [0, 0])[1])
        
        reader.close()
        
        # Check for anomalies
        if metadata["fps"] and (metadata["fps"] < 15 or metadata["fps"] > 60):
            metadata["anomalies"].append(f"Unusual FPS: {metadata['fps']}")
        
        if metadata["resolution"] and (metadata["resolution"][0] < 240 or metadata["resolution"][1] < 240):
            metadata["anomalies"].append(f"Low resolution: {metadata['resolution']}")
    
    except Exception as e:
        metadata["error"] = str(e)
    
    return metadata

