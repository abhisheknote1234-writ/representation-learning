import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import ScatterPlot from './components/ScatterPlot';
import ResultsView from './components/ResultsView';
import WorkflowView from './components/WorkflowView';
import EvaluationRubric from './components/EvaluationRubric';

function App() {
  const [currentView, setCurrentView] = useState('EXPLORER');
  const [data, setData] = useState([]);
  const [activeModel, setActiveModel] = useState('SIMCLR');
  const [activeMode, setActiveMode] = useState('Whole');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Fetch the exported UI data JSON
    fetch('/ui_data.json')
      .then(res => {
        if (!res.ok) throw new Error("Could not load ui_data.json. Make sure the export script finished running.");
        return res.json();
      })
      .then(jsonData => {
        setData(jsonData);
        setLoading(false);
      })
      .catch(err => {
        console.error(err);
        setError(err.message);
        setLoading(false);
      });
  }, []);

  return (
    <div className="dashboard-container">
      <Sidebar 
        currentView={currentView}
        setCurrentView={setCurrentView}
        activeModel={activeModel}
        setActiveModel={setActiveModel}
        activeMode={activeMode}
        setActiveMode={setActiveMode}
      />
      
      <div className="main-content glass-panel">
        {currentView === 'RESULTS' ? (
          <ResultsView />
        ) : currentView === 'EXPLANATION' ? (
          <WorkflowView />
        ) : currentView === 'EVALUATION' ? (
          <EvaluationRubric />
        ) : (
          <>
            {loading && (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-secondary)' }}>
                Loading embeddings...
              </div>
            )}
            
            {error && (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#ff7b72', padding: 20, textAlign: 'center' }}>
                {error}
              </div>
            )}

            {!loading && !error && (
              <ScatterPlot 
                data={data} 
                activeModel={activeModel} 
                activeMode={activeMode} 
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default App;
