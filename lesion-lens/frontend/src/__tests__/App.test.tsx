import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from './App';
import * as api from './api';

// Mock the API
vi.mock('./api', () => ({
  predict: vi.fn(),
  checkHealth: vi.fn(),
}));

describe('App', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    // Mock health check to return healthy
    api.checkHealth.mockResolvedValue({
      status: 'ok',
      model_loaded: true,
      model_version: 'test-model',
      device: 'cpu',
      uptime_seconds: 100,
    });
  });

  it('renders header and disclaimer', () => {
    render(<App />);
    
    expect(screen.getByText('Lesion Lens')).toBeInTheDocument();
    expect(screen.getByText(/Educational and research prototype/)).toBeInTheDocument();
  });

  it('shows dropzone in idle state', () => {
    render(<App />);
    
    expect(screen.getByText(/Drop dermoscopic image here/)).toBeInTheDocument();
    expect(screen.getByText(/or click to browse/)).toBeInTheDocument();
  });

  it('transitions to ready state when file selected', async () => {
    render(<App />);
    
    const file = new File(['test'], 'test.jpg', { type: 'image/jpeg' });
    const input = screen.getByLabelText(/file upload/i);
    
    await userEvent.upload(input, file);
    
    expect(screen.getByText(/Analyze/)).toBeInTheDocument();
  });

  it('shows error for oversized file', async () => {
    render(<App />);
    
    // Create a file that's too large (mock)
    const largeFile = new File(['x'.repeat(11 * 1024 * 1024)], 'large.jpg', { 
      type: 'image/jpeg' 
    });
    const input = screen.getByLabelText(/file upload/i);
    
    await userEvent.upload(input, largeFile);
    
    expect(screen.getByText(/exceeds 10 MB limit/)).toBeInTheDocument();
  });

  it('shows error for unsupported file type', async () => {
    render(<App />);
    
    const pdfFile = new File(['test'], 'test.pdf', { type: 'application/pdf' });
    const input = screen.getByLabelText(/file upload/i);
    
    await userEvent.upload(input, pdfFile);
    
    expect(screen.getByText(/Unsupported format/)).toBeInTheDocument();
  });

  it('calls API and shows results on analyze', async () => {
    const mockResponse = {
      request_id: 'test123',
      model_version: 'test-model',
      top3: [
        { code: 'nv', name: 'Melanocytic nevi', confidence: 0.8 },
        { code: 'bkl', name: 'Benign keratosis-like lesions', confidence: 0.1 },
        { code: 'mel', name: 'Melanoma', confidence: 0.05 },
      ],
      risk: {
        tier: 'benign_appearing',
        label: 'Benign-appearing pattern',
        review_probability: 0.07,
        rationale: 'Test rationale',
      },
      uncertainty: { tta_agreement: 0.95, entropy_norm: 0.3, ood_flag: false },
      explanation: {
        method: 'gradcam',
        target_class: 'nv',
        layer: 'bn2',
        heatmap_overlay_png_b64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', // 1x1 transparent PNG
        width: 100,
        height: 100,
      },
      timing_ms: { preprocess: 10, inference: 50, explain: 80, total: 140 },
      disclaimer: 'Test disclaimer',
    };
    
    api.predict.mockResolvedValue(mockResponse);
    
    render(<App />);
    
    const file = new File(['test'], 'test.jpg', { type: 'image/jpeg' });
    const input = screen.getByLabelText(/file upload/i);
    await userEvent.upload(input, file);
    
    const analyzeButton = screen.getByRole('button', { name: /Analyze/i });
    await userEvent.click(analyzeButton);
    
    // Should show scanning state
    expect(screen.getByText(/Analyzing/)).toBeInTheDocument();
    
    // Wait for results
    await waitFor(() => {
      expect(screen.getByText(/Analysis Complete/)).toBeInTheDocument();
    });
    
    expect(screen.getByText(/Melanocytic nevi/)).toBeInTheDocument();
    expect(screen.getByText(/Benign-appearing pattern/)).toBeInTheDocument();
  });

  it('shows error state when API fails', async () => {
    api.predict.mockRejectedValue(new Error('API Error'));
    
    render(<App />);
    
    const file = new File(['test'], 'test.jpg', { type: 'image/jpeg' });
    const input = screen.getByLabelText(/file upload/i);
    await userEvent.upload(input, file);
    
    const analyzeButton = screen.getByRole('button', { name: /Analyze/i });
    await userEvent.click(analyzeButton);
    
    await waitFor(() => {
      expect(screen.getByText(/Analysis Failed/)).toBeInTheDocument();
    });
    
    expect(screen.getByRole('button', { name: /Try Again/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /New Image/i })).toBeInTheDocument();
  });

  it('disclaimer banner always visible', () => {
    render(<App />);
    
    const disclaimer = screen.getByText(/Educational and research prototype/);
    expect(disclaimer).toBeInTheDocument();
    expect(disclaimer).toHaveStyle({ position: 'fixed', bottom: '0' });
  });
});

describe('API client', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    global.fetch = vi.fn();
  });

  it('throws ApiError for 413', async () => {
    global.fetch.mockResolvedValue({
      ok: false,
      status: 413,
      json: async () => ({
        error: { code: 'file_too_large', message: 'Too large', request_id: 'abc' }
      }),
    });

    const { predict } = await import('./api');
    const file = new File(['x'.repeat(11 * 1024 * 1024)], 'test.jpg', { type: 'image/jpeg' });
    
    await expect(predict(file)).rejects.toMatchObject({
      code: 'file_too_large',
      status: 413,
    });
  });

  it('throws ApiError for 429 with retry-after', async () => {
    global.fetch.mockResolvedValue({
      ok: false,
      status: 429,
      headers: new Headers({ 'Retry-After': '30' }),
      json: async () => ({
        error: { code: 'rate_limited', message: 'Rate limited', request_id: 'abc' }
      }),
    });

    const { predict } = await import('./api');
    const file = new File(['test'], 'test.jpg', { type: 'image/jpeg' });
    
    await expect(predict(file)).rejects.toMatchObject({
      code: 'rate_limited',
      status: 429,
    });
  });
});