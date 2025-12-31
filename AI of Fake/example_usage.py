"""
Example script demonstrating how to use the AI vs Real Detection API.
"""

import requests
import json
from pathlib import Path


def detect_image(image_path: str, api_url: str = "http://localhost:8000"):
    """
    Detect if an image is AI-generated or real.
    
    Args:
        image_path: Path to the image file
        api_url: Base URL of the API
    """
    print(f"\n🔍 Analyzing image: {image_path}")
    
    with open(image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f"{api_url}/detect/image", files=files)
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n✅ Classification: {result['classification']}")
        print(f"📊 Confidence: {result['confidence']:.2%}")
        print(f"\n📝 Explanation:")
        print(json.dumps(result['explanation'], indent=2))
        return result
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return None


def detect_video(video_path: str, api_url: str = "http://localhost:8000"):
    """
    Detect if a video is AI-generated or real.
    
    Args:
        video_path: Path to the video file
        api_url: Base URL of the API
    """
    print(f"\n🔍 Analyzing video: {video_path}")
    
    with open(video_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f"{api_url}/detect/video", files=files)
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n✅ Classification: {result['classification']}")
        print(f"📊 Confidence: {result['confidence']:.2%}")
        print(f"\n📝 Explanation:")
        print(json.dumps(result['explanation'], indent=2))
        return result
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return None


def check_api_health(api_url: str = "http://localhost:8000"):
    """Check if the API is running."""
    try:
        response = requests.get(f"{api_url}/health")
        if response.status_code == 200:
            print("✅ API is healthy and running")
            return True
        else:
            print(f"⚠️ API returned status code: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the backend is running.")
        print("   Start it with: cd backend && python -m uvicorn main:app --reload")
        return False


if __name__ == "__main__":
    # Check API health
    if not check_api_health():
        exit(1)
    
    # Example usage
    print("\n" + "="*60)
    print("AI vs Real Detection - Example Usage")
    print("="*60)
    
    # Example 1: Detect an image
    # Replace with your image path
    image_path = "path/to/your/image.jpg"
    if Path(image_path).exists():
        detect_image(image_path)
    else:
        print(f"\n⚠️ Image not found: {image_path}")
        print("   Please update the path in the script or provide a valid image path.")
    
    # Example 2: Detect a video
    # Replace with your video path
    video_path = "path/to/your/video.mp4"
    if Path(video_path).exists():
        detect_video(video_path)
    else:
        print(f"\n⚠️ Video not found: {video_path}")
        print("   Please update the path in the script or provide a valid video path.")
    
    print("\n" + "="*60)
    print("Example completed!")
    print("="*60)

