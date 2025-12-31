import React from 'react';

function Results({ result }) {
  if (!result) return null;

  const { classification, confidence, explanation } = result;
  const confidencePercent = Math.round(confidence * 100);
  const isAI = classification === 'AI-generated';

  return (
    <div className="results show">
      <div className="result-header">
        <span className={`classification-badge ${isAI ? 'ai' : 'real'}`}>
          {classification}
        </span>
        <span className="confidence-score">
          Confidence: {confidencePercent}%
        </span>
      </div>

      <div className="confidence-bar">
        <div
          className="confidence-fill"
          style={{ width: `${confidencePercent}%` }}
        >
          {confidencePercent}%
        </div>
      </div>

      <div className="explanation">
        <h3>Detection Signals:</h3>
        <ul>
          {explanation.artifacts && explanation.artifacts.length > 0 && (
            <>
              <li><strong>Artifacts:</strong></li>
              {explanation.artifacts.map((artifact, idx) => (
                <li key={idx} style={{ paddingLeft: '20px' }}>• {artifact}</li>
              ))}
            </>
          )}
          
          {explanation.signals && explanation.signals.length > 0 && (
            <>
              <li><strong>Signals:</strong></li>
              {explanation.signals.map((signal, idx) => (
                <li key={idx} style={{ paddingLeft: '20px' }}>• {signal}</li>
              ))}
            </>
          )}

          {explanation.metadata && (
            <>
              <li><strong>Metadata:</strong></li>
              <li style={{ paddingLeft: '20px' }}>
                EXIF Data: {explanation.metadata.has_exif ? 'Present' : 'Missing'}
              </li>
              {explanation.metadata.anomalies && explanation.metadata.anomalies.length > 0 && (
                explanation.metadata.anomalies.map((anomaly, idx) => (
                  <li key={idx} style={{ paddingLeft: '20px' }}>• {anomaly}</li>
                ))
              )}
            </>
          )}

          {explanation.temporal_inconsistencies && (
            <>
              <li><strong>Temporal Analysis:</strong></li>
              {explanation.temporal_inconsistencies.map((inconsistency, idx) => (
                <li key={idx} style={{ paddingLeft: '20px' }}>• {inconsistency}</li>
              ))}
            </>
          )}

          {explanation.face_consistency && (
            <>
              <li><strong>Face Consistency:</strong> {explanation.face_consistency}</li>
              {explanation.face_anomalies && explanation.face_anomalies.length > 0 && (
                explanation.face_anomalies.map((anomaly, idx) => (
                  <li key={idx} style={{ paddingLeft: '20px' }}>• {anomaly}</li>
                ))
              )}
            </>
          )}

          {explanation.blinking_pattern && (
            <li><strong>Blinking Pattern:</strong> {explanation.blinking_pattern}</li>
          )}

          {explanation.lip_sync && (
            <li><strong>Lip Sync:</strong> {explanation.lip_sync}</li>
          )}
        </ul>
      </div>
    </div>
  );
}

export default Results;

