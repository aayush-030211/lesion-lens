// Hook for deterministic case seed from file hash

import { useState, useCallback } from 'react';

export function useCaseSeed() {
  const [seed, setSeed] = useState<number | null>(null);
  const [caseId, setCaseId] = useState<string | null>(null);

  const computeSeed = useCallback(async (file: File): Promise<number> => {
    const buffer = await file.arrayBuffer();
    const hashBuffer = await crypto.subtle.digest('SHA-256', buffer);
    const hashArray = new Uint8Array(hashBuffer);
    // First 4 bytes as uint32
    const seedValue = (hashArray[0] << 24) | (hashArray[1] << 16) | (hashArray[2] << 8) | hashArray[3];
    const caseIdValue = `CASE·${seedValue.toString(16).toUpperCase().padStart(4, '0')}`;
    
    setSeed(seedValue);
    setCaseId(caseIdValue);
    
    return seedValue;
  }, []);

  const reset = useCallback(() => {
    setSeed(null);
    setCaseId(null);
  }, []);

  return { seed, caseId, computeSeed, reset };
}