import React, { useMemo } from 'react';
import Plotly from 'plotly.js-dist-min';
import createPlotlyComponent from 'react-plotly.js/factory';

const factory = typeof createPlotlyComponent === 'function' ? createPlotlyComponent : createPlotlyComponent.default;
const Plot = factory(Plotly);

const ScatterPlot = ({ data, activeModel, activeMode }) => {
  // Filter data
  const filteredData = useMemo(() => {
    return data.filter(d => d.model === activeModel && d.mode === activeMode);
  }, [data, activeModel, activeMode]);

  // Group by class
  const plotData = useMemo(() => {
    const classes = [...new Set(filteredData.map(d => d.class_name))];
    
    return classes.map(cls => {
      const clsData = filteredData.filter(d => d.class_name === cls);
      
      // Store image urls in customdata so they can be accessed on hover
      return {
        x: clsData.map(d => d.x),
        y: clsData.map(d => d.y),
        mode: 'markers',
        type: 'scattergl', // Use WebGL for performance
        name: cls,
        text: clsData.map(d => d.class_name),
        customdata: clsData.map(d => d.image_url),
        hovertemplate: '<b>%{text}</b><br><extra></extra>', // Clean tooltip
        marker: {
          size: 6,
          opacity: 0.7,
          line: { width: 0 }
        }
      };
    });
  }, [filteredData]);

  // Custom hover logic to render images (handled via plotly events if needed, but for simplicity we rely on native tooltips or a custom overlay if we had more time. 
  // Plotly doesn't natively render img tags in hovers easily without HTML enabled in layout. 
  // We'll stick to a clean GL scatter plot.)

  const layout = {
    autosize: true,
    plot_bgcolor: 'transparent',
    paper_bgcolor: 'transparent',
    font: { color: '#e6edf3', family: 'Inter' },
    margin: { l: 40, r: 40, b: 40, t: 40 },
    xaxis: { showgrid: false, zeroline: false, visible: false },
    yaxis: { showgrid: false, zeroline: false, visible: false },
    legend: {
      itemsizing: 'constant',
      font: { color: '#8b949e' }
    },
    hovermode: 'closest'
  };

  const config = {
    displayModeBar: true,
    displaylogo: false,
    responsive: true
  };

  return (
    <div className="plot-container">
      <Plot
        data={plotData}
        layout={layout}
        config={config}
        style={{ width: '100%', height: '100%' }}
        useResizeHandler={true}
      />
    </div>
  );
};

export default ScatterPlot;
