// Analyze button with ThreeUI shader button or fallback

import React from 'react';
import { ThreeUISlot, FallbackComponents } from '../lib/threeui';

interface AnalyzeButtonProps {
  onClick: () => void;
  disabled?: boolean;
  loading?: boolean;
  children?: React.ReactNode;
}

export function AnalyzeButton({ onClick, disabled, loading, children }: AnalyzeButtonProps) {
  return (
    <ThreeUISlot
      slotName="AnalyzeButton"
      fallback={
        <FallbackComponents.AnalyzeButton
          onClick={onClick}
          disabled={disabled || loading}
          aria-busy={loading}
        >
          {loading ? (
            <>
              <span className="flex items-center gap-2">
                <svg className="w-5 h-5 animate-spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" strokeDasharray="31.4 31.4" strokeDashoffset="31.4" />
                </svg>
                Scanning...
              </span>
            </>
          ) : (
            children || 'Analyze'
          )}
        </FallbackComponents.AnalyzeButton>
      }
    >
      {/* ThreeUI ShaderButton would go here after inventory */}
      <FallbackComponents.AnalyzeButton
        onClick={onClick}
        disabled={disabled || loading}
        aria-busy={loading}
      >
        {loading ? 'Scanning...' : (children || 'Analyze')}
      </FallbackComponents.AnalyzeButton>
    </ThreeUISlot>
  );
}