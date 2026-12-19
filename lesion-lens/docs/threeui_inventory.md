# ThreeUI Inventory Plan

## Objective
Before writing any ThreeUI JSX, install the pinned package, enumerate every named export, record props/runtime/asset needs for each component we intend to use, and map each UI slot to a verified export or a confirmed fallback.

## Steps

1. **Install pinned ThreeUI**
   ```bash
   cd frontend && npm install @designcodeio/threeui@1.0.0
   ```

2. **Enumerate exports**
   ```bash
   # List all named exports from the package
   node -e "const pkg = require('@designcodeio/threeui'); console.log(Object.keys(pkg).join('\n'))"
   # Check .d.ts files
   ls node_modules/@designcodeio/threeui/*.d.ts
   ```

3. **For each target component, record:**
   - Export name (exact)
   - Props interface (from .d.ts or threeui.com)
   - Runtime: Three.js/WebGL, Canvas 2D, or iframe
   - Asset requirements (files in `lib-dist/assets/`)
   - Community vs Pro edition
   - Version added/changed

4. **Map slots:**

   | Slot | Preferred Export | Verified? | Props Needed | Runtime | Assets Needed | Fallback |
   |------|------------------|-----------|--------------|---------|---------------|----------|
   | Ambient Background | `PredictiveArcCanvas` | ❌ | variant, opacity, pause | WebGL? | ? | `CanvasParticleField` |
   | Idle Centerpiece | `DiagnosticsPanel` | ❌ | variant, mode, speed, size, opacity, color | iframe? | ? | `CanvasDiagnosticsVisual` |
   | Analyze Button | Shader Button (Chrome Upload / Liquid Glass / Intelligence Glow / Plasma) | ❌ | disabled, loading, keyboard | WebGL? | ? | `FallbackComponents.AnalyzeButton` |
   | Result Frame | `CrossBeam` (Frame Beam) | ❌ | - | WebGL? | ? | CSS gradient border |

5. **Document findings in `docs/threeui_inventory.md`**

6. **Copy assets if needed**
   ```bash
   # If any component needs assets from lib-dist/assets/
   cp -r node_modules/@designcodeio/threeui/lib-dist/assets/* frontend/public/threeui-assets/
   ```

## Verification Checklist

- [ ] Package version pinned in package.json
- [ ] Lockfile committed
- [ ] Every named export listed
- [ ] Target component props documented
- [ ] Runtime type confirmed (WebGL/Canvas/iframe)
- [ ] Asset dependencies identified
- [ ] Community vs Pro confirmed
- [ ] Fallback component implemented for each slot
- [ ] ErrorBoundary + Suspense wrapper tested
- [ ] Reduced motion behavior verified

## Notes

- ThreeUI 1.x API may differ significantly from 0.x (e.g., `AtTheHorizon` removed)
- Some "Diagnostics Panel" references may be to Pro-only iframe components
- Shader buttons in catalog: Chrome Upload, Liquid Glass, Intelligence Glow, Plasma, Iridescent Glass, Dithered Hold
- "Glass AI" button not found in catalog
- Design reference: https://threeui.com/browse?sort=recent