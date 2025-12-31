import React, { useState } from 'react';
import axios from 'axios';
import Results from './Results';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function VideoUpload() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
      setResult(null);
      
      // Create preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(selectedFile);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.currentTarget.classList.add('dragover');
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('dragover');
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('dragover');
    
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile && droppedFile.type.startsWith('video/')) {
      setFile(droppedFile);
      setError(null);
      setResult(null);
      
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(droppedFile);
    } else {
      setError('Please drop a video file');
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a video file');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post(`${API_URL}/detect/video`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setResult(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Error processing video. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="upload-card">
      <h2>Video Detection</h2>
      
      <div
        className="upload-area"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <input
          type="file"
          accept="video/*"
          onChange={handleFileChange}
          id="video-upload"
        />
        <label htmlFor="video-upload">
          <p>🎥 Click to upload or drag and drop</p>
          <p style={{ fontSize: '0.9rem', color: '#666', marginTop: '10px' }}>
            Supports: MP4, AVI, MOV, MKV
          </p>
        </label>
        
        {file && (
          <div className="preview">
            <p style={{ marginBottom: '10px', fontWeight: 'bold' }}>
              Selected: {file.name}
            </p>
            <video src={preview} controls style={{ maxWidth: '100%' }} />
          </div>
        )}
        
        <button
          className="upload-button"
          onClick={handleUpload}
          disabled={!file || loading}
        >
          {loading ? 'Analyzing...' : 'Detect'}
        </button>
      </div>

      {error && <div className="error">{error}</div>}

      {loading && <div className="loading">Analyzing video... This may take a while.</div>}

      {result && <Results result={result} />}
    </div>
  );
}

export default VideoUpload;

