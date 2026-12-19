// Disclaimer banner - visible in every UI state

import React from 'react';
import { DISCLAIMER } from '../constants';

export function DisclaimerBanner() {
  return (
    <div
      className="fixed bottom-0 left-0 right-0 z-50 glass border-t border-hairline px-4 py-3"
      role="contentinfo"
      aria-label="Disclaimer"
    >
      <div className="max-w-6xl mx-auto flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs text-muted">
        <div className="flex items-center gap-2">
          <svg className="w-4 h-4 flex-shrink-0 text-primary" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
            <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          <span>{DISCLAIMER}</span>
        </div>
        <div className="flex items-center gap-4 text-muted/60 font-mono">
          <a href="#about" className="hover:text-text transition-colors">About</a>
          <a href="#limitations" className="hover:text-text transition-colors">Limitations</a>
          <a href="#cite" className="hover:text-text transition-colors">Citation</a>
        </div>
      </div>
    </div>
  );
}