// Dropzone card for image upload

import React, { useState, useCallback, useRef, DragEvent, ChangeEvent } from 'react';
import { useCaseSeed } from '../hooks/useCaseSeed';
import { MAX_UPLOAD_BYTES } from '../types';

type DropzoneState = 'idle' | 'dragging' | 'file-selected' | 'error';

interface DropzoneCardProps {
  onFileSelect: (file: File) => void;
  disabled?: boolean;
  state: DropzoneState;
  error?: string;
}

export function DropzoneCard({ onFileSelect, disabled, state, error }: DropzoneCardProps) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { computeSeed, caseId, reset } = useCaseSeed();

  const handleFileSelect = useCallback(async (file: File) => {
    if (disabled) return;
    
    // Validate
    if (file.size > MAX_UPLOAD_BYTES) {
      throw new Error(`File exceeds ${MAX_UPLOAD_BYTES / 1024 / 1024} MB limit`);
    }
    
    const validTypes = ['image/jpeg', 'image/png', 'image/webp'];
    if (!validTypes.includes(file.type)) {
      throw new Error('Unsupported format. Use JPEG, PNG, or WebP.');
    }

    // Create preview
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    
    // Compute case seed
    await computeSeed(file);
    
    onFileSelect(file);
  }, [disabled, computeSeed, onFileSelect]);

  const handleDrop = useCallback((e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    
    if (disabled) return;
    
    const file = e.dataTransfer.files[0];
    if (file) {
      try {
        handleFileSelect(file);
      } catch (err) {
        console.error(err);
      }
    }
  }, [disabled, handleFileSelect]);

  const handleDragOver = useCallback((e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) {
      e.currentTarget.classList.add('border-primary', 'bg-primary/5');
    }
  }, [disabled]);

  const handleDragLeave = useCallback((e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.classList.remove('border-primary', 'bg-primary/5');
  }, []);

  const handleClick = useCallback(() => {
    if (!disabled) {
      fileInputRef.current?.click();
    }
  }, [disabled]);

  const handleInputChange = useCallback((e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      try {
        handleFileSelect(file);
      } catch (err) {
        console.error(err);
      }
    }
    // Reset input to allow same file selection again
    e.target.value = '';
  }, [handleFileSelect]);

  const handleRemove = useCallback(() => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(null);
    reset();
  }, [previewUrl, reset]);

  // Cleanup on unmount
  React.useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  return (
    <div className="relative glass rounded-2xl p-6 max-w-3xl w-full mx-auto animate-slide-up">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={handleInputChange}
        className="hidden"
        id="file-upload"
        disabled={disabled}
      />

      {/* Drop zone or preview */}
      {previewUrl ? (
        <div className="relative aspect-[4/3] rounded-xl overflow-hidden glass">
          <img
            src={previewUrl}
            alt="Selected lesion image"
            className="w-full h-full object-cover"
          />
          <button
            onClick={handleRemove}
            className="absolute top-3 right-3 glass rounded-full p-2 hover:bg-white/10 transition-colors"
            aria-label="Remove image"
          >
            <svg className="w-5 h-5 text-text" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
          
          {/* Case ID badge */}
          {caseId && (
            <div className="absolute bottom-3 left-3 glass px-3 py-1 rounded-full text-xs font-mono">
              {caseId}
            </div>
          )}
        </div>
      ) : (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onClick={handleClick}
          className={`
            aspect-[4/3] rounded-xl border-2 border-dashed transition-all duration-200 cursor-pointer
            ${disabled ? 'opacity-50 cursor-not-allowed' : ''}
            ${state === 'dragging' ? 'border-primary bg-primary/5' : 'border-hairline hover:border-primary/50'}
          `}
          role="button"
          tabIndex={disabled ? -1 : 0}
          onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') handleClick(); }}
        >
          <div className="flex flex-col items-center justify-center h-full p-8 text-center">
            <div className="glass rounded-full p-4 mb-4 inline-flex">
              <svg className="w-8 h-8 text-primary" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="1.5">
                <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
              </svg>
            </div>
            <p className="font-medium text-text">Drop dermoscopic image here</p>
            <p className="text-sm text-muted mt-1">or click to browse (JPEG, PNG, WebP ≤ {MAX_UPLOAD_BYTES / 1024 / 1024} MB)</p>
            <p className="text-xs text-muted/60 mt-4 font-mono">Drag & drop · Click · Paste · Keyboard</p>
          </div>
        </div>
      )}

      {/* Error state */}
      {error && (
        <div className="mt-4 p-3 glass rounded-lg border border-error/30 bg-error/10 animate-fade-in" role="alert">
          <div className="flex items-center gap-2 text-error text-sm">
            <svg className="w-4 h-4 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
            </svg>
            <span>{error}</span>
          </div>
        </div>
      )}

      {/* Format hint */}
      {!previewUrl && !error && (
        <p className="mt-4 text-xs text-muted/60 text-center">
          Supported: JPEG, PNG, WebP · Max {MAX_UPLOAD_BYTES / 1024 / 1024} MB · Dermoscopic images only
        </p>
      )}
    </div>
  );
}