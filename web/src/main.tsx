import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './styles/analog-studio.css';
import './styles/luthier-3d.css';

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Root element #root not found');
}

ReactDOM.createRoot(rootEl).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
