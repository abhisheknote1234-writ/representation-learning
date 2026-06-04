import React from 'react';
import { Settings2, Image as ImageIcon, Box, BarChart2, Compass, BookOpen, FileText } from 'lucide-react';

const Sidebar = ({ currentView, setCurrentView, activeModel, setActiveModel, activeMode, setActiveMode }) => {
  return (
    <div className="sidebar glass-panel">
      <div className="sidebar-header">
        <h1>Latent Space Explorer</h1>
        <p>UMAP projections of SSL embeddings</p>
      </div>

      <div className="control-group" style={{ marginBottom: '16px' }}>
        <div className="btn-group">
          <button 
            className={`btn-toggle ${currentView === 'EXPLORER' ? 'active' : ''}`}
            onClick={() => setCurrentView('EXPLORER')}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}
          >
            <Compass size={16} /> Explorer
          </button>
          <button 
            className={`btn-toggle ${currentView === 'RESULTS' ? 'active' : ''}`}
            onClick={() => setCurrentView('RESULTS')}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}
          >
            <BarChart2 size={16} /> Results
          </button>
          <button 
            className={`btn-toggle ${currentView === 'EXPLANATION' ? 'active' : ''}`}
            onClick={() => setCurrentView('EXPLANATION')}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}
          >
            <BookOpen size={16} /> Workflow
          </button>
          <button 
            className={`btn-toggle ${currentView === 'EVALUATION' ? 'active' : ''}`}
            onClick={() => setCurrentView('EVALUATION')}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px' }}
          >
            <FileText size={16} /> Rubric
          </button>
        </div>
      </div>

      {currentView === 'EXPLORER' && (
        <>
          <div className="control-group">
        <label>
          <Settings2 size={14} style={{ display: 'inline', marginRight: 8 }} />
          Model Architecture
        </label>
        <div className="btn-group">
          <button 
            className={`btn-toggle ${activeModel === 'SIMCLR' ? 'active' : ''}`}
            onClick={() => setActiveModel('SIMCLR')}
          >
            SimCLR
          </button>
          <button 
            className={`btn-toggle ${activeModel === 'MAE' ? 'active' : ''}`}
            onClick={() => setActiveModel('MAE')}
          >
            MAE
          </button>
        </div>
      </div>

      <div className="control-group">
        <label>
          <ImageIcon size={14} style={{ display: 'inline', marginRight: 8 }} />
          Image Mode
        </label>
        <div className="btn-group">
          <button 
            className={`btn-toggle ${activeMode === 'Whole' ? 'active' : ''}`}
            onClick={() => setActiveMode('Whole')}
          >
            Whole Image
          </button>
          <button 
            className={`btn-toggle ${activeMode === 'Cropped' ? 'active' : ''}`}
            onClick={() => setActiveMode('Cropped')}
          >
            Cropped (BBox)
          </button>
        </div>
      </div>
    </>
  )}

      <div className="control-group" style={{ marginTop: 'auto' }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'center', color: 'var(--text-secondary)' }}>
          <Box size={16} />
          <span style={{ fontSize: 12 }}>Data downsampled to 1,500 points per subset for performance.</span>
        </div>
      </div>
    </div>
  );
};

export default Sidebar;
