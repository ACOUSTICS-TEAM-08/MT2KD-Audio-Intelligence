# MT2KD: Multi-Task Knowledge Distillation for Unified Speech, Audio Tagging & Speaker Verification

> **NGIT / KMEC Project School — Acoustics Domain (Team: `ACOUSTICS-TEAM-08`)**  
> A lightweight, offline **19.31M-parameter Conformer** student model trained via Multi-Teacher Knowledge Distillation (MT2KD) to perform **Automatic Speech Recognition (ASR)**, **201-Class Audio Tagging (AT)**, and **Speaker Verification (SV)** in a single unified forward pass.

---

## 1. Project Overview

Deploying three separate deep neural networks for ASR, Audio Tagging, and Speaker Verification incurs high memory usage (>1.2 GB VRAM), redundant feature extraction, and high latency. Based on **MT2KD** (*Yang et al., IEEE TASLP 2025*), this project unifies all three tasks into one compact student model with **>65% parameter compression** and **zero external cloud APIs**.

### Key Enhancements Over the Base Paper
- **Ultra-Lightweight 19.31M Conformer-v5 Student:** Compressed from the base paper's 66M model down to **19.31M** parameters for fast CPU and edge inference.
- **Hierarchical Feature Routing:** Speaker Verification (SV) taps intermediate **Stack-3** representations (preserving vocal tract characteristics), while ASR and Audio Tagging branch from the final encoder layer—preventing negative task transfer.
- **Noise-Robust Training & Zero Speech Bias:** Non-speech environmental sounds (e.g., dog bark, guitar, fireworks) trigger accurate event tags without false speech hallucinations.
- **Full-Stack Web Studio:** Self-contained **FastAPI + React/Vite** web application (`http://localhost:8000`) with live waveform visualization, microphone recording, and 45 pre-loaded test samples.

---

## 2. Project Flow (Training & Inference)

### A. 2-Stage Multi-Teacher Knowledge Distillation (Training Flow)
```text
Unlabeled Audio
      │
      ├──► [ Frozen ASR Teacher: Whisper large-v3 ] ──► L1 Embedding Loss ──┐
      ├──► [ Frozen AT Teacher: BEATs ]             ──► BCE Logit Loss    ──┼──► [ Conformer-v5 Student (19.31M) ]
      └──► [ Frozen SV Teacher: ECAPA-TDNN ]        ──► Cosine Sim Loss   ──┘          (Stage 1: Feature Alignment)
                                                                                         │
                                                                                         ▼
                                                                           (Stage 2: Supervised Fine-Tuning)
                                                                            ├── Stack-3     ──► SV Head (ASP)
                                                                            └── Final Layer ──► ASR & AT Heads
```

### B. Live Inference Flow (Deployed Web Studio)
```text
Raw Audio (.wav / .mp3 / .flac / Mic)
        │
        ▼
[ Preprocessing ] ──► 16 kHz Mono Resampling ──► 80-ch Log Mel-Filterbank (25ms / 10ms) + CMVN
        │
        ▼
[ Conformer-v5 Student Backbone (19.31M Params) ]
        │
        ├──► Intermediate Stack-3 ──► [ SV Head (ASP) ] ──► 192-D L2-Normalized Embedding (Cosine Match)
        │
        └──► Final Encoder Layer  ──┬──► [ ASR Head ] ────► SentencePiece BPE Transcription
                                    └──► [ AT Head ] ─────► 201-Class Environmental Sound Probabilities
```

---

## 3. Benchmark Results (`MT2KD-v2` vs. `MT2KD-v5`)

| Task / Metric | MT2KD-v2 (Previous) | MT2KD-v5 (New) | Verdict |
| :--- | :---: | :---: | :--- |
| **Clean ASR — LibriSpeech** (`13 clips`) | — | **0.00% WER / 0.00% CER** | Perfect on seen-domain clean speech |
| **Noisy ASR — LibriSpeech @ 0–3 dB** (`21 clips`) | 58.90% WER | **31.78% WER** (`24.11% @ 3 dB`) | Major upgrade (**-27.1% WER**) |
| **Audio Tagging — Single Event Top-1** (`25 clips`) | 2/25 (8.0%) | **6/25 (24.0%)** (`52.0%` w/ parent) | **3×** better Top-1 precision |
| **Audio Tagging — Multi-Event Recall** (`60 events`) | — | **Recall@5: 40.0%**, **@10: 53.3%** | Moderate polyphonic recall |
| **Speaker Verification — Noise Robustness** (`24 pairs`) | — | **24/24 Matched** (`@ 0.45, 0 dB`) | Very Strong |
| **Speaker Verification — 6-Speaker Set** (`66 pairs`) | — | **100.0% Accuracy** | Excellent separation |

---

## 4. Repository Structure

```text
MT2KD-Audio-Intelligence/
├── server.py               # FastAPI REST backend (/analyze, /verify, /health)
├── model_engine.py         # PyTorch Conformer-v5 inference engine
├── requirements.txt        # Python dependencies
├── start_website.bat       # 1-click Windows launcher
├── model/
│   ├── mt2kd_conformer_v5.pt   # 19.31M unified student checkpoint
│   ├── bpe.model               # SentencePiece BPE tokenizer
│   └── labels.json             # 201 AudioSet/FSD class labels
└── dist/                   # Compiled React/Vite frontend + 45 test samples
```

---

## 5. Quick Start (Run Locally)

### Windows (1-Click)
1. Double-click **`start_website.bat`**.
2. Open your browser to **`http://localhost:8000`**.

### Manual Launch
```bash
pip install -r requirements.txt
python server.py
```
Then open **`http://localhost:8000`** in Chrome or Edge.
