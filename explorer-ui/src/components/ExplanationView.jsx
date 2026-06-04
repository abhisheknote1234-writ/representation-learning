import React from 'react';
import { Search, Bug, Code, CheckCircle, ArrowRight } from 'lucide-react';

const ExplanationView = () => {
  return (
    <div className="explanation-container">
      <div className="results-header">
        <h2>Debugging the Representation Pipeline</h2>
        <p>A step-by-step breakdown of how the metric bugs were found and resolved.</p>
      </div>

      <div className="flow-diagram">
        {/* Step 1 */}
        <div className="flow-step glass-panel">
          <div className="step-icon" style={{ backgroundColor: 'rgba(88, 166, 255, 0.1)' }}>
            <Search size={24} color="#58a6ff" />
          </div>
          <div className="step-content">
            <h3>1. The Anomaly</h3>
            <p>Downstream metrics (Linear Probe 85%) indicated a highly performant model, but Geometry metrics reported <strong>2048 Dead Dimensions</strong> and a near-zero mAP. This mathematical contradiction triggered a full pipeline audit.</p>
          </div>
        </div>

        <ArrowRight size={24} color="var(--border-color)" className="flow-arrow" />

        {/* Step 2 */}
        <div className="flow-step glass-panel">
          <div className="step-icon" style={{ backgroundColor: 'rgba(210, 153, 34, 0.1)' }}>
            <Bug size={24} color="#d29922" />
          </div>
          <div className="step-content">
            <h3>2. The Root Cause</h3>
            <p>Tracing <code>geometry.py</code> revealed that <strong>L2-Normalization</strong> was applied before computing variance. On a unit hypersphere, per-dimension variance drops to ~0.0005, which is always below the 0.01 threshold—falsely flagging every dimension as "dead".</p>
          </div>
        </div>

        <ArrowRight size={24} color="var(--border-color)" className="flow-arrow" />

        {/* Step 3 */}
        <div className="flow-step glass-panel">
          <div className="step-icon" style={{ backgroundColor: 'rgba(188, 140, 255, 0.1)' }}>
            <Code size={24} color="#bc8cff" />
          </div>
          <div className="step-content">
            <h3>3. Dual Extraction Fix</h3>
            <p>The code was refactored to use <code>extract_features_dual()</code>, yielding both raw and normalized vectors. Uniformity uses the normalized sphere, while Participation Ratio and Dead Dimensions now correctly measure the raw representation magnitudes.</p>
          </div>
        </div>

        <ArrowRight size={24} color="var(--border-color)" className="flow-arrow" />

        {/* Step 4 */}
        <div className="flow-step glass-panel">
          <div className="step-icon" style={{ backgroundColor: 'rgba(63, 185, 80, 0.1)' }}>
            <CheckCircle size={24} color="#3fb950" />
          </div>
          <div className="step-content">
            <h3>4. Metrics Restored</h3>
            <p>Re-running the pipeline on raw features restored Dead Dimensions to 0 and Participation Ratio to 16.2. FAISS search depth was also expanded to fix the truncated mAP calculation (restoring it to ~24.7%).</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ExplanationView;
