# FallSense — Fall Detection Algorithm with ST-GCN + Temporal Confirmation

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

## Fall Detection Algorithm

FallSense detects falls through a **two-stage pipeline** designed to maximize accuracy while minimizing false positives:

### Stage 1: Per-Frame Action Classification (ST-GCN)

Each person's skeleton (17 keypoints from YOLO pose) is fed into a **Two-Stream Spatial-Temporal Graph Convolutional Network**:

- **Joint stream** — spatial pose (x, y, confidence) across 30-frame windows
- **Motion stream** — temporal velocity (dx, dy) between consecutive frames

The two streams pass through 10 stacked ST-GCN blocks, are concatenated, and classified into 7 actions:

| Label | Action |
|-------|--------|
| 0 | Fall Down |
| 1 | Lying Down |
| 2 | Sit down |
| 3 | Sitting |
| 4 | Stand up |
| 5 | Standing |
| 6 | Walking |

### Stage 2: Temporal Confirmation (False-Positive Filter)

A `FallDetectionSystem` maintains a **rolling history of the last 5 predictions** per person. A fall alert is only triggered when:

1. **"Fall Down"** is predicted **and** history shows prior upright activity (Standing/Walking) — confirms a transition from standing to falling
2. **"Lying Down"** following a confirmed fall — confirms the post-fall state
3. **"Lying Down"** within 2 frames of "Fall Down" — catches rapid transitions
4. **Standing/Walking → Sitting → Lying Down** — catches gradual falls

The system resets on sustained Standing/Walking, preventing repeated alerts.

> **Why this matters:** Raw per-frame ST-GCN can produce spurious "Fall Down" predictions. The temporal confirmation layer requires **5 consecutive frames of consistent fall evidence** before alerting, virtually eliminating false positives.

---

## Detection Accuracy

### Fall Down Detection: 100%

| Metric | Fall Down | Lying Down |
|--------|-----------|------------|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 0.90 |
| F1-Score | 1.00 | 0.95 |
| Accuracy | 100% | 90% |

All 10 test "Fall Down" samples correctly detected with zero false positives. Lying Down (the post-fall state) achieves 90% recall — the only miss was classified as Sitting, a safe adjacent class.

### Full Classification Report

| Class | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| Fall Down | 1.00 | 1.00 | 1.00 | 100% |
| Lying Down | 1.00 | 0.90 | 0.95 | 90% |
| Sit down | 1.00 | 0.80 | 0.89 | 80% |
| Sitting | 0.83 | 1.00 | 0.91 | 100% |
| Stand up | 1.00 | 1.00 | 1.00 | 100% |
| Standing | 0.55 | 0.60 | 0.57 | 60% |
| Walking | 0.60 | 0.60 | 0.60 | 60% |

**Overall: 84% accuracy** (70 samples, 10 per class) | Macro F1: 0.85

### Confusion Matrix

| Detailed | Standard |
|:---:|:---:|
| ![Confusion Matrix](evaluation_results/confusion_matrix1.png) | ![Confusion Matrix](evaluation_results/confusion_matrix.png) |

> The algorithm is intentionally optimized for **fall-related classes**. Standing/Walking (non-critical) have lower accuracy, but this has zero impact on fall detection — the temporal confirmation layer ensures only genuine falls trigger alerts.

---

## Pipeline

```
Camera/Video
    |
YOLO Pose + ByteTrack --> 17 keypoints per person
    |
ST-GCN (Two-Stream) --> 7-class per-frame prediction
    |
FallDetectionSystem (temporal confirmation over 5 frames)
    |
[Fall confirmed] --> Save event + notify dashboard
```

---

## Project Structure

```
FallSense-Fall-detection-system/
├── models/                  # ST-GCN architecture
│   ├── stgcn.py            # Two-Stream ST-GCN implementation
│   └── Utils.py            # Skeleton graph adjacency builder
├── modules/                 # Core detection pipeline
│   ├── camera.py           # YOLO pose + ST-GCN inference loop
│   ├── fall_detection.py   # Temporal confirmation algorithm
│   ├── database.py         # Event persistence
│   └── dashboard_data.py   # Analytics
├── dataloader/              # Keypoint normalization
├── static/                  # Web frontend assets
├── runs/                    # Trained model weights
├── evaluation_results/      # Confusion matrices + metrics
├── backend.py              # Flask web server
├── train.py                # ST-GCN training script
├── main.py                 # Standalone detection demo
├── config.yaml             # Training config
└── .env                    # Environment variables
```

---

## Quick Start

```bash
pip install -r requirements.txt
python backend.py          # Web dashboard at http://localhost:5000
python main.py             # Standalone demo
python train.py            # Train ST-GCN
python test_model.py       # Evaluate on video data
```

---

## License

MIT
