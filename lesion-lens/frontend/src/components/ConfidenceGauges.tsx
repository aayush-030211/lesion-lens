// Confidence gauge bars for top predictions

import React from 'react';
import type { Top3Prediction } from '../types';

interface ConfidenceGaugesProps {
  predictions: Top3Prediction[];
}

export function ConfidenceGauges({ predictions }: ConfidenceGaugesProps) {
  return (
    <div className="space-y-3" role="group" aria-label="Prediction confidence">
      {predictions.map((pred, i) => (
        <div key={pred.code} className="space-y-1">
          <div className="flex justify-between text-sm">
            <div className="flex items-center gap-2">
              <span className="font-mono text-primary w-6 text-center">{i + 1}</span>
              <span className="font-medium text-text truncate">{pred.name}</span>
              <span className="font-mono text-muted whitespace-nowrap">{pred.code.toUpperCase()}</span>
            </div>
            <span className="font-mono text-text whitespace-nowrap">
              {(pred.confidence * 100).toFixed(1)}%
            </span>
          </div>
          <meter
            value={pred.confidence}
            min={0}
            max={1}
            low={0.33}
            high={0.66}
            optimum={1}
            className="w-full h-2"
            aria-label={`${pred.name} confidence`}
          />
        </div>
      ))}
    </div>
  );
}