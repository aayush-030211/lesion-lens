// ThreeUI Boundary component with error fallback

import React, { Suspense, ErrorBoundary, ReactNode } from 'react';

interface ThreeUIBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
  slotName: string;
}

interface ThreeUIBoundaryState {
  hasError: boolean;
  error: Error | null;
}

export class ThreeUIBoundary extends ErrorBoundary<ThreeUIBoundaryProps, ThreeUIBoundaryState> {
  state: ThreeUIBoundaryState = { hasError: false, error: null };

  static getDerivedStateFromError(error: Error): ThreeUIBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.warn(`[ThreeUI] ${this.props.slotName} failed:`, error);
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback || null;
    }
    return this.props.children;
  }
}

// Wrapper for lazy ThreeUI components with Suspense
export function ThreeUISlot({
  slotName,
  children,
  fallback,
}: {
  slotName: string;
  children: ReactNode;
  fallback: ReactNode;
}) {
  return (
    <ThreeUIBoundary slotName={slotName} fallback={fallback}>
      <Suspense fallback={fallback}>
        {children}
      </Suspense>
    </ThreeUIBoundary>
  );
}