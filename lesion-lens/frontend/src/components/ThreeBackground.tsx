// Ambient background with ThreeUI integration

import React from 'react';
import { ThreeUISlot, CanvasParticleField } from '../lib/threeui';
import { useWebGL } from '../hooks/useWebGL';

export function ThreeBackground({ seed = 0 }: { seed?: number }) {
  const webgl = useWebGL();
  const reducedMotion = useReducedMotion();

  // Use ThreeUI's PredictiveArcCanvas if available
  // For now, always use fallback since we need to verify exports first
  return (
    <ThreeUISlot
      slotName="AmbientBackground"
      fallback={<CanvasParticleField seed={seed} />}
    >
      {/* ThreeUI PredictiveArcCanvas would go here after inventory */}
      {/* <PredictiveArcCanvas variant="signal-particles" opacity={0.3} pause={reducedMotion} /> */}
      <CanvasParticleField seed={seed} />
    </ThreeUISlot>
  );
}

// Re-export for convenience
import { useReducedMotion } from '../hooks/useReducedMotion';