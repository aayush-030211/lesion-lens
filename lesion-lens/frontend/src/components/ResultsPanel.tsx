// Results panel with side-by-side original and Grad-CAM

import React, { useState, useRef, useEffect } from 'react';
import type { PredictResponse, Top3Prediction } from '../types';
import { RiskBadge } from './RiskBadge';
import { ConfidenceGauges } from './ConfidenceGauges';
import { DisclaimerBanner } from './DisclaimerBanner';

interface ResultsPanelProps {
  response: PredictResponse;
  originalPreview: string;
  onRetry: () => void;
}

export function ResultsPanel({ response, originalPreview, onRetry }: ResultsPanelProps) {
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.5);
  const [activeExplanationClass, setActiveExplanationClass] = useState(response.explanation.target_class);
  const containerRef = useRef<HTMLDivElement>(null);
  const originalImgRef = useRef<HTMLImageElement>(null);
  const heatmapImgRef = useRef<HTMLImageElement>(null);

  // Sync scroll/zoom between original and heatmap
  useEffect(() => {
    const original = originalImgRef.current;
    const heatmap = heatmapImgRef.current;
    const container = containerRef.current;
    
    if (!original || !heatmap || !container) return;

    const handleScroll = () => {
      if (heatmap) {
        heatmap.style.transform = original.style.transform;
      }
    };

    const handleWheel = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const scale = Math.min(Math.max(1, (original.width / original.naturalWidth) * (e.deltaY < 0 ? 1.1 : 0.9)), 5);
        original.style.transform = `scale(${scale})`;
        if (heatmap) heatmap.style.transform = `scale(${scale})`;
      }
    };

    container.addEventListener('scroll', handleScroll);
    container.addEventListener('wheel', handleWheel, { passive: false });
    
    return () => {
      container.removeEventListener('scroll', handleScroll);
      container.removeEventListener('wheel', handleWheel);
    };
  }, []);

  // Decode heatmap base64
  const heatmapSrc = `data:image/png;base64,${response.explanation.heatmap_overlay_png_b64}`;

  return (
    <div className="glass rounded-2xl overflow-hidden animate-slide-up">
      {/* Results header */}
      <div className="p-6 border-b border-hairline">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div>
            <h2 className="text-xl font-medium text-text">Analysis Complete</h2>
            <p className="text-sm text-muted mt-1">
              Request ID: <code className="font-mono">{response.request_id}</code> · 
              Model: <code className="font-mono">{response.model_version}</code>
            </p>
          </div>
          <div className="flex items-center gap-3">
            <RiskBadge tier={response.risk.tier} label={response.risk.label} />
            <button
              onClick={onRetry}
              className="glass px-4 py-2 rounded-lg text-sm font-mono border border-hairline hover:border-primary/50 transition-colors"
            >
              <svg className="w-4 h-4 inline mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
              </svg>
              Retake
            </button>
          </div>
        </div>
      </div>

      {/* Side-by-side comparison */}
      <div className="relative" ref={containerRef}>
        <div className="grid grid-cols-1 lg:grid-cols-2 overflow-hidden">
          {/* Original image */}
          <div className="relative aspect-[4/3] overflow-auto bg-base/50">
            <img
              ref={originalImgRef}
              src={originalPreview}
              alt="Original dermoscopic image"
              className="w-full h-auto transform-origin-top-left transition-transform duration-100"
              style={{ transformOrigin: 'top left' }}
            />
            <div className="absolute bottom-3 left-3 glass px-3 py-1 rounded-full text-xs font-mono">
              Original
            </div>
          </div>

          {/* Grad-CAM overlay */}
          <div className="relative aspect-[4/3] overflow-auto bg-base/50">
            <img
              ref={heatmapImgRef}
              src={originalPreview}
              alt="Original image for heatmap overlay"
              className="w-full h-auto transform-origin-top-left transition-transform duration-100 absolute inset-0"
              style={{ transformOrigin: 'top left', opacity: 1 - heatmapOpacity }}
            />
            <img
              src={heatmapSrc}
              alt={`Grad-CAM heatmap for ${response.explanation.target_class}`}
              className="w-full h-auto transform-origin-top-left transition-transform duration-100 absolute inset-0 object-cover"
              style={{ transformOrigin: 'top left', opacity: heatmapOpacity }}
            />
            <div className="absolute bottom-3 left-3 glass px-3 py-1 rounded-full text-xs font-mono">
              Grad-CAM: {response.explanation.target_class.toUpperCase()}
            </div>
          </div>
        </div>

        {/* Opacity slider */}
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 glass px-6 py-3 rounded-xl shadow-xl flex items-center gap-4 z-10">
          <svg className="w-5 h-5 text-muted" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="1.5">
            <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 3v11.25A2.25 2.25 0 006 16.5h2.25M3.75 3h-1.5m1.5 0h16.5m-16.5 0a2.25 2.25 0 00-2.25 2.25v11.25A2.25 2.25 0 006 19.5h2.25m-4.5 0H3.75m16.5-11.25a2.25 2.25 0 012.25-2.25H21a2.25 2.25 0 012.25 2.25v11.25A2.25 2.25 0 0118.75 21H16.5m0-11.25h1.5m-1.5 0l-3.75 3.75m13.5-3.75l-3.75 3.75m-7.5 0l7.5 7.5" />
          </svg>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={heatmapOpacity}
            onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
            className="flex-1 max-w-xs"
            aria-label="Heatmap opacity"
          />
          <span className="text-sm font-mono text-text w-10 text-right">{Math.round(heatmapOpacity * 100)}%</span>
        </div>
      </div>

      {/* Details panel */}
      <div className="p-6 border-t border-hairline">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Top predictions */}
          <div>
            <h3 className="font-medium text-text mb-3 flex items-center gap-2">
              <svg className="w-5 h-5 text-primary" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
              </svg>
              Top Predictions
            </h3>
            <div className="space-y-2">
              {response.top3.map((pred: Top3Prediction, i: number) => (
                <div key={pred.code} className="glass rounded-lg p-3 flex items-center gap-3">
                  <span className="font-mono text-primary w-6 text-center">{i + 1}</span>
                  <div className="flex-1 min-w-0">
                    <div className="flex justify-between text-sm">
                      <span className="font-medium text-text truncate pr-2">{pred.name}</span>
                      <span className="font-mono text-text whitespace-nowrap">{pred.code.toUpperCase()}</span>
                    </div>
                    <div className="h-1.5 bg-white/10 rounded-full overflow-hidden mt-1">
                      <div
                        className="h-full bg-primary transition-all duration-700 ease-out"
                        style={{ width: `${pred.confidence * 100}%` }}
                      />
                    </div>
                  </div>
                  <span className="font-mono text-text whitespace-nowrap">
                    {(pred.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Uncertainty & explanation info */}
          <div>
            <h3 className="font-medium text-text mb-3 flex items-center gap-2">
              <svg className="w-5 h-5 text-primary" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                <path strokeLinecap="round" strokeLinejoin="round" d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z" />
              </svg>
              Uncertainty & Explanation
            </h3>
            <div className="space-y-3">
              <div className="glass rounded-lg p-3">
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-muted">TTA Agreement</span>
                  <span className="font-mono text-text">{(response.uncertainty.tta_agreement * 100).toFixed(1)}%</span>
                </div>
                <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-benign transition-all duration-700"
                    style={{ width: `${response.uncertainty.tta_agreement * 100}%` }}
                  />
                </div>
              </div>
              
              <div className="glass rounded-lg p-3">
                <div className="flex justify-between text-sm mb-1">
                  <span className="text-muted">Normalized Entropy</span>
                  <span className="font-mono text-text">{response.uncertainty.entropy_norm.toFixed(2)}</span>
                </div>
                <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-review transition-all duration-700"
                    style={{ width: `${response.uncertainty.entropy_norm * 100}%` }}
                  />
                </div>
              </div>

              <div className="glass rounded-lg p-3">
                <div className="flex items-center gap-2">
                  <span className={response.uncertainty.ood_flag ? 'text-error' : 'text-benign'}>
                    {response.uncertainty.ood_flag ? (
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
                      </svg>
                    ) : (
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 0112 5.25c-3.426 0-6.481 1.328-8.768 3.632m8.768 7.25a15.925 15.925 0 01-4.803 1.485" />
                      </svg>
                    )}
                  </span>
                  <span className="text-sm font-medium">
                    {response.uncertainty.ood_flag ? 'Out-of-distribution detected' : 'In-distribution'}
                  </span>
                </div>
              </div>

              <div className="glass rounded-lg p-3">
                <p className="text-sm text-muted mb-2">Explanation method</p>
                <div className="flex items-center gap-2 text-sm">
                  <code className="glass px-2 py-1 rounded font-mono">{response.explanation.method.toUpperCase()}</code>
                  <span className="text-muted">Target: {response.explanation.target_class.toUpperCase()}</span>
                  <span className="text-muted">Layer: {response.explanation.layer}</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Risk rationale */}
        <div className="mt-6 glass rounded-lg p-4">
          <h3 className="font-medium text-text mb-2 flex items-center gap-2">
            <svg className="w-5 h-5 text-primary" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            Risk Assessment Rationale
          </h3>
          <p className="text-sm text-muted">{response.risk.rationale}</p>
          <p className="text-xs text-muted/60 mt-2">
            Review group probability: {(response.risk.review_probability * 100).toFixed(1)}%
          </p>
        </div>

        {/* Timing */}
        <div className="mt-4 glass rounded-lg p-3">
          <div className="grid grid-cols-4 text-center text-xs">
            <div>
              <div className="font-mono text-text">{response.timing_ms.preprocess.toFixed(0)}</div>
              <div className="text-muted">Preprocess</div>
            </div>
            <div>
              <div className="font-mono text-text">{response.timing_ms.inference.toFixed(0)}</div>
              <div className="text-muted">Inference</div>
            </div>
            <div>
              <div className="font-mono text-text">{response.timing_ms.explain.toFixed(0)}</div>
              <div className="text-muted">Explain</div>
            </div>
            <div>
              <div className="font-mono text-text">{response.timing_ms.total.toFixed(0)}</div>
              <div className="text-muted">Total</div>
            </div>
          </div>
        </div>
      </div>

      {/* Disclaimer */}
      <DisclaimerBanner />
    </div>
  );
}