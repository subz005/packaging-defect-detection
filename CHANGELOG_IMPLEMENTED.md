# Implemented Upgrade Checklist

- [x] Real held-out test metrics and per-class results
- [x] Confusion matrices and evaluation curves
- [x] CPU latency/FPS benchmark
- [x] Dataset imbalance analysis and augmentation tooling
- [x] Unit, integration and Flask route tests
- [x] Per-class confidence thresholds
- [x] Graceful model failure and health endpoint
- [x] Dashboard reads real metrics artifacts
- [x] Editable cost profiles and cost trends
- [x] Critical e-mail alert integration
- [x] PASS/FAIL/HOLD conveyor simulation
- [x] Low-confidence review queue and active-learning labels
- [x] Scheduled retraining and model versioning
- [x] Grad-CAM/saliency explainability
- [x] Unknown/uncertain defect state
- [x] LLM reasoning with offline fallback
- [x] Drift monitoring
- [x] YOLO/RT-DETR benchmark runner
- [x] ByteTrack video tracking
- [x] Docker and GitHub Actions
- [x] RBAC and audit trail
- [x] Forecasting, REST API, SPC and ROI dashboard

## Unified Camera Fix — July 2026
- Removed the separate mobile camera page from navigation; `/phone-camera` and `/live-camera` now redirect to the unified `/inspection` page.
- Replaced laptop-only OpenCV camera polling in the UI with one reusable browser WebRTC camera component.
- Added the same responsive camera component to both Inspection and Advanced QC.
- Added Android/iPhone rear-camera preference, iOS `playsinline` handling, permission diagnostics, camera switching, live frame scanning and automatic inspection.
- Fixed the `Live Camera API unavailable` dead end: on insecure HTTP or unsupported browsers, Use Camera now launches native camera capture and inspects the photo automatically.
- Added `RUN_UNIFIED_HTTPS_WINDOWS.bat` for trusted live camera access on laptop, Android and iPhone.
- Updated launcher guidance to prevent `https://LAN-IP:5000` TLS-to-HTTP `Bad request version` errors.
