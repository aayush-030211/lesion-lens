// Idle hero centerpiece with telemetry

import React, { useEffect, useState } from 'react';
import { ThreeUISlot, CanvasDiagnosticsVisual } from '../lib/threeui';
import { api, HealthResponse } from '../api';
import { useWebGL } from '../hooks/useWebGL';

export function DiagnosticsHero() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const webgl = useWebGL();
  const reducedMotion = useReducedMotion();

  useEffect(() => {
    let mounted = true;
    
    const fetchHealth = async () => {
      try {
        const data = await api.checkHealth();
        if (mounted) setHealth(data);
      } catch {
        if (mounted) setHealth({ status: 'down', model_loaded: false, model_version: 'unknown', device: 'unknown', uptime_seconds: 0 });
      }
    };

    fetchHealth();
    const interval = setInterval(fetchHealth, 30000); // Poll every 30s
    
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <div className="flex flex-col items-center gap-6 z-20 animate-fade-in">
      {/* ThreeUI Diagnostics Panel or fallback */}
      <ThreeUISlot
        slotName="IdleCenterpiece"
        fallback={<CanvasDiagnosticsVisual />}
      >
        {/* ThreeUI DiagnosticsPanel would go here after inventory */}
        <CanvasDiagnosticsVisual />
      </ThreeUISlot>

      {/* Telemetry lines - real data only */}
      <div className="font-mono text-xs text-muted/80 space-y-1 w-full max-w-xs text-center">
        {health ? (
          <>
            <div className="flex justify-between">
              <span>Status</span>
              <span className={health.status === 'ok' ? 'text-benign' : health.status === 'degraded' ? 'text-review' : 'text-error'}>
                {health.status.toUpperCase()}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Model</span>
              <span>{health.model_version}</span>
            </div>
            <div className="flex justify-between">
              <span>Device</span>
              <span>{health.device.toUpperCase()}</span>
            </div>
            <div className="flex justify-between">
              <span>Uptime</span>
              <span>{Math.floor(health.uptime_seconds)}s</span>
            </div>
          </>
        ) : (
          <>
            <div className="flex justify-between"><span>Status</span><span className="text-error">OFFLINE</span></div>
            <div className="flex justify-between"><span>Model</span><span>—</span></div>
            <div className="flex justify-between"><span>Device</span><span>—</span></div>
            <div className="flex justify-between"><span>Uptime</span><span>—</span></div>
          </>
        )}
      </div>
    </div>
  );
}