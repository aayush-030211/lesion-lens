# Dependency & Architecture Graphs

This document contains Mermaid diagrams for the Lesion Lens architecture, data flow, and dependency graphs. Render in any Markdown viewer with Mermaid support (GitHub, VS Code, Obsidian, Notion, etc.).

---

## 🏗 System Architecture

```mermaid
flowchart TB
    subgraph Client["🌐 Client Browser"]
        UI["React + Vite + TS + Tailwind"]
        State["State Machine\nidle → ready → scanning → results → error"]
        Art["Generative Art\nListening Constellations"]
        UI --> State
        UI --> Art
    end

    subgraph Frontend["⚛️ Frontend :5173"]
        API_Client["api.ts\nTyped Client"]
        Components["Components\nThreeBackground, DiagnosticsHero,\nDropzoneCard, ScanLoader,\nResultsPanel, RiskBadge,\nConfidenceGauges, DisclaimerBanner"]
        Hooks["Hooks\nuseReducedMotion, useCaseSeed, useWebGL"]
        Lib["Lib\nMulberry32, SimplexNoise, CurlNoise,\nThreeUI Wrappers + Fallbacks"]
        
        UI --> API_Client
        UI --> Components
        Components --> Hooks
        Components --> Lib
        API_Client -->|HTTP/JSON| Backend
    end

    subgraph Backend["🐍 Backend :8000"]
        FastAPI["FastAPI + Uvicorn"]
        Security["Security Middleware\nRate Limit, CORS, Headers,\nRequest ID, Upload Validation"]
        Preprocess["preprocess.py\nSINGLE SOURCE OF TRUTH"]
        Model["EfficientNet-B0\ntimm"]
        GradCAM["Grad-CAM Engine\nHook-based + Sanity Checks"]
        Risk["Risk Classifier\nThreshold Logic"]
        Calibration["Temperature Scaling\nLBFGS"]
        Thresholds["Threshold Tuning\nReview/LowConf/OOD"]
        Evaluator["Evaluator\nBootstrap CI + Slices"]
        
        FastAPI --> Security
        FastAPI -->|/predict| Preprocess
        FastAPI -->|/health| Model
        FastAPI -->|/model-info| Model
        Preprocess --> Model
        Model --> GradCAM
        Model --> Risk
        Model --> Calibration
        Calibration --> Thresholds
        Risk --> Thresholds
        Evaluator -.->|One-time| Model
    end

    subgraph Data["💾 Data Layer"]
        HAM10000["HAM10000\n10,015 images\n7,470 lesions"]
        Splits["splits.json\nLesion-level\nStratifiedGroupKFold"]
        Checkpoints["checkpoints/\nbest.pt + metadata"]
        Synthetic["Synthetic Fixture\n200 images, 7 classes"]
        
        HAM10000 --> Splits
        Splits --> Model
        Synthetic -.->|Smoke Test| Splits
        Model --> Checkpoints
    end

    %% Styling
    classDef frontend fill:#1e1e2e,stroke:#67E8F9,stroke-width:2px,color:#E6EDF3
    classDef backend fill:#1e1e2e,stroke:#FBBF24,stroke-width:2px,color:#E6EDF3
    classDef data fill:#1e1e2e,stroke:#2DD4BF,stroke-width:2px,color:#E6EDF3
    classDef client fill:#1e1e2e,stroke:#FB7185,stroke-width:2px,color:#E6EDF3
    
    class UI,State,Art,API_Client,Components,Hooks,Lib frontend
    class FastAPI,Security,Preprocess,Model,GradCAM,Risk,Calibration,Thresholds,Evaluator backend
    class HAM10000,Splits,Checkpoints,Synthetic data
    class Client client
```

---

## 🔄 Data Flow: `/predict` Request

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend (:5173)
    participant A as API (:8000)
    participant P as Preprocess
    participant M as Model
    participant G as Grad-CAM
    participant R as Risk Classifier

    U->>F: Drag & drop image
    F->>F: Validate (size, type)
    F->>F: Compute SHA-256 → Case Seed
    F->>F: Show preview + Case ID
    U->>F: Click "Analyze"
    F->>A: POST /predict (multipart)
    A->>A: Rate limit check
    A->>A: Validate upload (magic bytes, pixels)
    A->>P: preprocess_for_inference(bytes)
    P->>P: EXIF transpose → RGB
    P->>P: Resize 224×224 antialias
    P->>P: Normalize (ImageNet)
    P->>A: Tensor [1,3,224,224] + metadata
    A->>M: TTA: 8 dihedral views
    M->>A: Logits [1,8,7] → mean → [1,7]
    A->>A: Apply temperature
    A->>A: Softmax → probs [7]
    A->>G: Grad-CAM on top-1 class
    G->>A: RGBA heatmap overlay (base64)
    A->>R: classify_risk(probs, entropy, thresholds)
    R->>A: RiskResult (tier, label, rationale)
    A->>F: PredictResponse JSON
    F->>F: Render ResultsPanel
    F->>U: Side-by-side + opacity slider
```

---

## 📦 Python Dependency Graph

```mermaid
flowchart TD
    subgraph Core["🔧 Core ML"]
        Torch["torch ≥2.3,<2.5"]
        TorchVision["torchvision ≥0.18,<0.19"]
        Timm["timm ≥1.0,<1.1"]
        NumPy["numpy ≥1.26,<2.0"]
        SciKit["scikit-learn ≥1.5,<2.0"]
    end

    subgraph Data["📊 Data"]
        Pandas["pandas ≥2.2,<3.0"]
        Pillow["pillow ≥10.0,<11.0"]
        OpenCV["opencv-python-headless ≥4.10,<5.0"]
        ImageHash["imagehash ≥4.3,<5.0"]
        Matplotlib["matplotlib ≥3.9,<4.0"]
    end

    subgraph API["🌐 API & Web"]
        FastAPI["fastapi ≥0.112,<0.113"]
        Uvicorn["uvicorn[standard] ≥0.30,<0.31"]
        PyDantic["pydantic ≥2.8,<3.0"]
        PyDanticSettings["pydantic-settings ≥2.3,<3.0"]
        SlowAPI["slowapi ≥0.1.9,<0.2"]
        PythonMultipart["python-multipart ≥0.0.9,<0.1"]
        TQDM["tqdm ≥4.66,<5.0"]
    end

    subgraph Optional["⭐ Optional"]
        Optuna["optuna ≥4.0,<5.0"]
    end

    subgraph Dev["🛠 Dev"]
        Pytest["pytest ≥8.2,<9.0"]
        Ruff["ruff ≥0.5,<1.0"]
        MyPy["mypy ≥1.11,<2.0"]
        PipAudit["pip-audit ≥2.7,<3.0"]
    end

    %% Core relationships
    Torch --> TorchVision
    Torch --> Timm
    Timm -.-> TorchVision
    Torch --> NumPy
    SciKit --> NumPy
    SciKit --> Pandas
    
    %% Data relationships
    Pandas --> NumPy
    Pillow --> NumPy
    OpenCV --> NumPy
    ImageHash --> Pillow
    Matplotlib --> NumPy
    
    %% API relationships
    FastAPI --> PyDantic
    FastAPI --> PyDanticSettings
    FastAPI --> PythonMultipart
    Uvicorn --> FastAPI
    SlowAPI --> FastAPI
    TQDM --> Torch
    
    %% Optional
    Optuna --> Torch
    Optuna --> NumPy
    
    %% Dev
    Pytest --> FastAPI
    Ruff --> Torch
    MyPy --> Torch
    PipAudit -.-> Torch

    classDef core fill:#0D1117,stroke:#EE4C2C,stroke-width:2px
    classDef data fill:#0D1117,stroke:#3776AB,stroke-width:2px
    classDef api fill:#0D1117,stroke:#009688,stroke-width:2px
    classDef opt fill:#0D1117,stroke:#FBBF24,stroke-width:2px,stroke-dasharray: 5 5
    classDef dev fill:#0D1117,stroke:#67E8F9,stroke-width:2px
    
    class Torch,TorchVision,Timm,NumPy,SciKit core
    class Pandas,Pillow,OpenCV,ImageHash,Matplotlib data
    class FastAPI,Uvicorn,PyDantic,PyDanticSettings,SlowAPI,PythonMultipart,TQDM api
    class Optuna opt
    class Pytest,Ruff,MyPy,PipAudit dev
```

---

## ⚛️ Frontend Dependency Graph

```mermaid
flowchart TD
    subgraph Framework["⚛️ Framework"]
        React["react ≥18.3"]
        ReactDOM["react-dom ≥18.3"]
        Vite["vite ≥5.4"]
        TS["typescript ≥5.6"]
    end

    subgraph Styling["🎨 Styling"]
        Tailwind["tailwindcss ≥3.4"]
        TailwindVite["@tailwindcss/vite ≥4.0"]
        FontInter["@fontsource-variable/inter ≥5.1"]
        FontMono["@fontsource-variable/jetbrains-mono ≥5.1"]
    end

    subgraph ThreeD["🌌 3D / ThreeUI"]
        Three["three ≥0.169"]
        ThreeUI["@designcodeio/threeui ≥1.0"]
    end

    subgraph Utils["🔧 Utilities"]
        Zod["zod ≥3.23"]
        Axios["fetch (native)"]
    end

    subgraph Testing["🧪 Testing"]
        Vitest["vitest ≥2.1"]
        RTL["@testing-library/react ≥16.0"]
        UserEvent["@testing-library/user-event ≥14.5"]
        JSDOM["jsdom ≥25.0"]
        Playwright["@playwright/test ≥1.48"]
        AxeCore["axe-core ≥4.10"]
    end

    subgraph Linting["🔍 Linting"]
        ESLint["eslint ≥9.13"]
        ReactHooks["eslint-plugin-react-hooks ≥5.0"]
        ReactRefresh["eslint-plugin-react-refresh ≥0.4"]
    end

    %% Relationships
    Vite --> React
    Vite --> ReactDOM
    Vite --> TS
    Vite --> Tailwind
    Vite --> TailwindVite
    
    React --> ReactDOM
    TS --> React
    
    ThreeUI --> Three
    ThreeUI --> React
    ThreeUI --> ReactDOM
    
    Zod --> React
    
    Vitest --> React
    Vitest --> TS
    RTL --> React
    UserEvent --> RTL
    JSDOM --> Vitest
    Playwright --> React
    AxeCore --> Playwright
    
    ESLint --> TS
    ESLint --> React
    ReactHooks --> ESLint
    ReactRefresh --> ESLint

    classDef frame fill:#0D1117,stroke:#61DAFB,stroke-width:2px
    classDef style fill:#0D1117,stroke:#06B6D4,stroke-width:2px
    classDef threed fill:#0D1117,stroke:#67E8F9,stroke-width:2px
    classDef util fill:#0D1117,stroke:#FBBF24,stroke-width:2px
    classDef test fill:#0D1117,stroke:#2DD4BF,stroke-width:2px
    classDef lint fill:#0D1117,stroke:#FB7185,stroke-width:2px
    
    class React,ReactDOM,Vite,TS frame
    class Tailwind,TailwindVite,FontInter,FontMono style
    class Three,ThreeUI threed
    class Zod util
    class Vitest,RTL,UserEvent,JSDOM,Playwright,AxeCore test
    class ESLint,ReactHooks,ReactRefresh lint
```

---

## 🎯 Training Pipeline Dependency Flow

```mermaid
flowchart TD
    subgraph Input["📥 Input"]
        Metadata["HAM10000_metadata.csv"]
        Images["Image folders"]
        Synthetic["Synthetic Fixture\n(make_synthetic_fixture.py)"]
    end

    subgraph Prepare["⚙️ Prepare"]
        LoadMeta["load_metadata()\nValidate: 1 image_id = 1 file\n1 lesion_id = 1 dx"]
        Split["split_by_lesion()\nStratifiedGroupKFold\n2-stage: 7→6 folds"]
        SearchSeed["search_split_seed()\n50 seeds, min class deviation"]
        WriteSplits["write_splits()\nsplits.json + SHA-256"]
        Verify["verify_splits()\nZero overlap, class presence,\nmin counts, near-duplicates"]
    end

    subgraph Train["🏋️ Train"]
        BuildModel["build_model()\nEfficientNet-B0 pretrained"]
        PhaseA["Phase A: Head Only (3 epochs)\nBackbone frozen, BN eval\nLR=1e-3"]
        PhaseB["Phase B: Fine-tune (≤40 epochs)\nFull unfreeze, AMP, channels_last\nAdamW param groups\nWarmup + Cosine\nEarly stop patience=8 on val macro-F1"]
        Checkpoint["make_checkpoint()\nState dict + config + thresholds\nSHA-256 verified on load"]
    end

    subgraph Calibrate["🌡️ Calibrate"]
        CollectLogits["collect_serving_logits()\nTTA-averaged val logits"]
        FitTemp["fit_temperature()\nLBFGS on val"]
        TuneThresholds["tune_thresholds()\nReview sens ≥0.95\nIn-dist false-OOD ≤5%"]
    end

    subgraph Evaluate["📊 Evaluate (One-time)"]
        Lock[".test_read_lock\nPrevents double-read"]
        Inference["TTA inference on test"]
        Metrics["compute_all_metrics()\nPer-class + aggregate +\nBootstrap CI (2000) +\nSlice analysis + Baselines"]
        Plots["Confusion matrix, Reliability,\nPer-class bars"]
        Report["eval_report.md"]
    end

    Metadata --> LoadMeta
    Images --> LoadMeta
    Synthetic -.->|Smoke| LoadMeta
    
    LoadMeta --> Split
    Split --> SearchSeed
    SearchSeed --> WriteSplits
    WriteSplits --> Verify
    
    Verify --> BuildModel
    BuildModel --> PhaseA
    PhaseA --> PhaseB
    PhaseB --> Checkpoint
    
    Checkpoint --> CollectLogits
    CollectLogits --> FitTemp
    FitTemp --> TuneThresholds
    TuneThresholds --> Checkpoint
    
    Checkpoint -.->|Lock| Lock
    Lock --> Inference
    Inference --> Metrics
    Metrics --> Plots
    Metrics --> Report
```

---

## 🧩 Component Composition (Frontend)

```mermaid
flowchart TD
    App["App.tsx\nState Machine"]
    
    subgraph Providers["🔌 Providers"]
        BrowserRouter["BrowserRouter"]
        StrictMode["React.StrictMode"]
    end
    
    subgraph Layout["📐 Layout"]
        ThreeBackground["ThreeBackground\nseed={caseSeed}"]
        Main["main\nmax-w-4xl centered"]
        Disclaimer["DisclaimerBanner\nfixed bottom z-50"]
    end
    
    subgraph Idle["😴 Idle State"]
        DiagnosticsHero["DiagnosticsHero\nReal /health telemetry"]
        DropzoneIdle["DropzoneCard\nstate=idle"]
    end
    
    subgraph Ready["✅ Ready State"]
        DropzoneReady["DropzoneCard\nstate=file-selected\npreview + Case ID"]
        AnalyzeBtn["AnalyzeButton\nThreeUI Shader / Fallback"]
    end
    
    subgraph Scanning["🔍 Scanning State"]
        ScanLoader["ScanLoader\nSweep animation\nProgress ring\nStep indicators"]
    end
    
    subgraph Results["📈 Results State"]
        ResultsPanel["ResultsPanel\nSide-by-side viewer\nOpacity slider\nTop-3 gauges\nUncertainty bars\nRisk rationale\nTiming"]
        RiskBadge["RiskBadge\nTier + label + icon"]
        ConfidenceGauges["ConfidenceGauges\n<meter> elements"]
    end
    
    subgraph Error["❌ Error State"]
        ErrorCard["Error Card\nFriendly message\nRetry / New Image\nRequest ID + Code"]
    end
    
    subgraph Hooks["🪝 Hooks"]
        UseReduced["useReducedMotion\nprefers-reduced-motion"]
        UseCaseSeed["useCaseSeed\nSHA-256 → uint32 → CASE·XXXX"]
        UseWebGL["useWebGL\nCanvas/WebGL detection"]
    end
    
    subgraph Lib["📚 Lib"]
        PRNG["Mulberry32\nFast deterministic PRNG"]
        Simplex["SimplexNoise\n2D noise + FBM"]
        Curl["CurlNoise\nDivergence-free flow"]
        ThreeUILib["ThreeUI Wrappers\nErrorBoundary + Suspense +\nCanvas 2D Fallbacks"]
    end

    BrowserRouter --> App
    StrictMode --> BrowserRouter
    
    App --> ThreeBackground
    App --> Main
    App --> Disclaimer
    
    Main --> Idle
    Main --> Ready
    Main --> Scanning
    Main --> Results
    Main --> Error
    
    Idle --> DiagnosticsHero
    Idle --> DropzoneIdle
    
    Ready --> DropzoneReady
    Ready --> AnalyzeBtn
    
    Scanning --> ScanLoader
    
    Results --> ResultsPanel
    ResultsPanel --> RiskBadge
    ResultsPanel --> ConfidenceGauges
    
    DropzoneIdle --> UseCaseSeed
    DropzoneReady --> UseCaseSeed
    ScanLoader --> UseReduced
    ThreeBackground --> UseReduced
    DiagnosticsHero --> UseWebGL
    AnalyzeBtn --> ThreeUILib
    
    PRNG --> UseCaseSeed
    PRNG --> Simplex
    PRNG --> Curl
    Simplex --> ThreeBackground
    Curl --> ThreeBackground
```

---

## 🔐 Security Flow

```mermaid
flowchart TD
    Request["Incoming Request"]
    
    subgraph Middleware["🛡 Middleware Stack"]
        RateLimit["Slowapi Rate Limit\n20 req/min"]
        CORS["CORS Allowlist\nallow_credentials=False"]
        RequestID["X-Request-ID Header\nUUID v4 (8 chars)"]
        SecurityHeaders["Security Headers\nCSP, X-Content-Type-Options,\nReferrer-Policy, Permissions-Policy"]
        Concurrency["Semaphore\nmax_concurrent=2"]
    end
    
    subgraph Validation["✅ Upload Validation"]
        SizeCheck["File Size ≤ 10 MB"]
        MagicBytes["Magic Bytes\nJPEG/PNG/WebP only"]
        PixelCap["Pixels ≤ 33,554,432\nDecompression bomb protection"]
        EXIF["EXIF Transpose → Strip"]
    end
    
    subgraph Processing["⚙️ Processing"]
        Preprocess["preprocess.py\nSingle source of truth"]
        Inference["Model + TTA\nDeterministic"]
        GradCAM["Grad-CAM Engine\nHook cleanup guaranteed"]
        Risk["Risk Classifier\nThresholds from checkpoint"]
    end
    
    subgraph Response["📤 Response"]
        Structured["PredictResponse\nPydantic validated"]
        NoLeak["No image bytes in logs\nNo filenames in logs"]
        Headers["X-Request-ID\nX-Process-Time-MS"]
    end
    
    Request --> RateLimit
    RateLimit --> CORS
    CORS --> RequestID
    RequestID --> SecurityHeaders
    SecurityHeaders --> Concurrency
    
    Concurrency --> SizeCheck
    SizeCheck --> MagicBytes
    MagicBytes --> PixelCap
    PixelCap --> EXIF
    
    EXIF --> Preprocess
    Preprocess --> Inference
    Inference --> GradCAM
    Inference --> Risk
    
    GradCAM --> Structured
    Risk --> Structured
    Structured --> NoLeak
    NoLeak --> Headers
    Headers --> Request
```

---

## 📝 How to Use These Diagrams

1. **GitHub**: Paste directly into README.md, issues, PRs — renders automatically
2. **VS Code**: Install "Markdown Preview Mermaid Support" extension
3. **Obsidian/Notion**: Native Mermaid support
4. **Mermaid Live Editor**: https://mermaid.live — paste any diagram to edit/export
5. **CI/CD**: Add to documentation pipeline with `mermaid-cli`

---

*Generated as part of Lesion Lens — Educational Dermoscopy Classifier*