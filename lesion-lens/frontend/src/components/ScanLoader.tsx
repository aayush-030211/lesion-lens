// Scan loader animation during inference

import React from 'react';
import { useReducedMotion } from '../hooks/useReducedMotion';

export function ScanLoader() {
  const reducedMotion = useReducedMotion();

  return (
    <div className="flex flex-col items-center gap-6 z-20 animate-fade-in" role="status" aria-live="polite">
      {/* Scan sweep animation */}
      <div className="relative w-full max-w-2xl aspect-[4/3]">
        <div className="absolute inset-0 glass rounded-xl border border-hairline" />
        
        {/* Sweep line */}
        <div
          className={`
            absolute left-0 right-0 h-[2px] bg-gradient-to-r from-transparent via-primary to-transparent
            origin-left animate-scan-sweep
            ${reducedMotion ? 'opacity-0' : ''}
          `}
          style={{ top: '50%' }}
          aria-hidden="true"
        />
        
        {/* Progress ring */}
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <svg className="w-24 h-24 text-primary/30" viewBox="0 0 100 100">
            <circle
              cx="50" cy="50" r="45"
              fill="none"
              stroke="currentColor"
              strokeWidth="3"
              strokeDasharray="283"
              strokeDashoffset="283"
              className={reducedMotion ? '' : 'animate-draw-circle'}
              style={{ transform: 'rotate(-90deg)', transformOrigin: 'center' }}
            />
          </svg>
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="glass rounded-full px-6 py-2 font-mono text-sm text-text">
              Analyzing...
            </div>
          </div>
        </div>
      </div>

      {/* Status text */}
      <div className="text-center space-y-1">
        <p className="font-medium text-text">Processing dermoscopic image</p>
        <p className="text-sm text-muted">Running TTA inference • Grad-CAM generation • Risk classification</p>
        <div className="flex items-center justify-center gap-2 mt-4">
          <span className="glass px-3 py-1 rounded-full text-xs font-mono text-primary">Preprocess</span>
          <span className="glass px-3 py-1 rounded-full text-xs font-mono text-muted">Inference</span>
          <span className="glass px-3 py-1 rounded-full text-xs font-mono text-muted">Explain</span>
        </div>
      </div>
    </div>
  );
}