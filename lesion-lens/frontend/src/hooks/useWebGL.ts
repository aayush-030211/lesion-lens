// Hook for WebGL availability detection

import { useEffect, useState } from 'react';

export function useWebGL(): boolean {
  const [webgl, setWebgl] = useState(true);

  useEffect(() => {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
    setWebgl(!!gl);
  }, []);

  return webgl;
}