# Art Philosophy: Listening Constellations

## Movement Overview

**Listening Constellations** is a generative instrument that appears to listen. It does not visualize data, diagnose, or represent biology. It is a quiet companion to the clinical workflow—a subtle acknowledgment that something is being observed, processed, understood.

The movement draws its name from two metaphors. *Listening* because the system receives an image and attends to it; the art responds to the same seed that drives the case identity, as if the particles themselves are tuned to the input. *Constellations* because particles briefly lock into honeycomb-like arrangements—geometric echoes of the pigment networks, reticular structures, and globular patterns that dermatoscopists recognize—before dissolving back into flow.

## Visual Language

### The Flow Field
Particles drift on a divergence-free curl-noise field. This is not random motion; it is a structured, incompressible flow that feels organic without being biological. The curl field is derived from simplex noise, seeded deterministically from the file hash. Every image yields a unique but reproducible flow.

### The Sweep Front
A vertical line sweeps left to right across the canvas at a slow, deliberate pace (approximately one crossing per 20 seconds). This is the "listening" gesture—a scanner, a reader, a moment of attention. Where the front passes, particles feel a subtle attractive force toward a hexagonal grid. They snap toward lattice points, forming momentary constellations: six-fold coordination, brief order emerging from flow.

### The Honeycomb Echo
The hexagonal snap is a *purely decorative* reference to dermoscopic geometry. In polarized light dermoscopy, pigment networks form reticular (honeycomb) patterns. Globules arrange in clusters. The art borrows this visual vocabulary without depicting any real lesion, any diagnostic feature, any clinical truth. It is an aesthetic resonance, not a representation.

### Dissolution
As the sweep front moves on, the attractive potential vanishes. Particles release from their lattice positions and return to the curl flow. The constellations dissolve. Nothing persists. This mirrors the clinical moment: the image is uploaded, analyzed, the result shown, and then the session ends. No data retained.

## Color Palette

Confined to the **cool clinical range**: cyan (180°) ± 30°, saturation 70–85%, lightness 50–65%. This is the color of medical displays, of transilluminated tissue, of calm focus. No warm tones, no high-contrast alerts, no diagnostic color coding (no red for danger, no green for safety). The art speaks the visual language of the workspace without borrowing its semantics.

## Determinism as Craft

The same image *always* produces the same art. The seed is the first 32 bits of SHA-256(file), fed to a Mulberry32 PRNG. This determinism serves two purposes:

1. **Identity**: The case ID (`CASE·7F3A`) displayed in the UI is derived from the same seed. The art *is* the visual fingerprint of the case.
2. **Trust**: In a system where the prediction must be deterministic, the art demonstrates that determinism visibly. The user can verify: reload the page, upload the same file, the particles trace the same paths.

The seed drives everything: noise offsets, particle spawn positions, sweep phase, hue drift, grid alignment. It never touches the request, the model, the prediction. The art and the science are causally independent—correlated only by the file hash.

## Performance as Constraint

**Canvas 2D only.** No WebGL, no Three.js, no heavy runtime. The fallback *is* the primary implementation. This ensures:
- Works on any device with a browser
- No GPU dependency
- Predictable frame budget (~1.5k particles desktop, 600 mobile)
- Graceful degradation under load (adaptive particle count)

Frame budget: 16ms (60fps) desktop, 33ms (30fps) mobile. If frame time exceeds budget for 3 consecutive frames, particle count reduces by 20%. The art yields to the science.

## Reduced Motion

When `prefers-reduced-motion` is set, the animation stops. A single static frame is rendered from the same seed—the sweep front at a fixed position, particles in their momentary constellation. The art becomes a still constellation. No information is lost; the case ID remains. The experience is complete without motion.

## The Seed Lab (Development Only)

Behind `?lab=1` in development builds, a control panel exposes the generative parameters:
- Previous / Next / Random / Jump-to-seed
- Particle count, noise scale, sweep speed, snap strength, hue range
- PNG export at current resolution

This is the artist's bench. It is stripped from production builds entirely—no dead code, no hidden routes. The production artifact is the tuned result, not the tuning process.

## What It Is Not

- Not a heatmap. Not a saliency map. Not a visualization of model attention.
- Not a loading spinner. Not a progress indicator. Not a distraction.
- Not biological. Not anatomical. Not diagnostic.
- Not generative in the sense of "AI art." The randomness is a tool, not an author.

## What It Is

A **generative instrument**. Tuned by hand. Seeded by data. Played by the sweep. Heard by the clinician who uploads an image and waits.

The particles listen. They align. They dissolve. The constellation was never there. The flow continues.