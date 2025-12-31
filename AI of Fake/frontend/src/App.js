import React, { useState } from 'react';
import ImageUpload from './components/ImageUpload';
import VideoUpload from './components/VideoUpload';
import './index.css';

function App() {
  return (
    <div className="app">
      <div className="header">
        <h1>AI vs Real Detection</h1>
        <p>Upload an image or video to detect if it's AI-generated or real</p>
      </div>
      
      <div className="upload-container">
        <ImageUpload />
        <VideoUpload />
      </div>
    </div>
  );
}

export default App;

