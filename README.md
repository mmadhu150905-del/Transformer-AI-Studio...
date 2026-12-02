# TransformerStudio AI — Architecture Deep Dive & Model Families Lab
**Module 10 · Machine Learning B02 Production Curriculum**
**Port: 8135**

---

## 📖 Overview

**TransformerStudio AI** is an interactive visual and analytical platform dedicated to mastering the internal mechanics of the **Transformer Architecture**, data flow through individual blocks, and the three dominant model paradigms: **Encoder-Only (BERT)**, **Decoder-Only (GPT)**, and **Encoder-Decoder (T5)**.

### Core Capabilities:
1. **Interactive Transformer Block Data Flow Tracer**:
   - Trace any custom sentence through 11 granular mathematical operations.
   - Inspect exact tensor shapes (e.g., $[B, T, d_{\text{model}}]$, $[B, H, T, d_k]$, $[B, H, T, T]$).
   - Visualize multi-head scaled dot-product attention matrices ($QK^T / \sqrt{d_k}$), Softmax normalization, and Pre-LN residual highways.
2. **Multi-Head Attention Visualizer**:
   - Compare **Bidirectional Attention (BERT)**, **Causal Triangular Masking (GPT)**, and **Cross-Attention (T5)**.
   - Live attention weight heatmaps across multiple attention heads.
3. **The 3 Model Families Arena**:
   - Direct architectural comparison across attention patterns, pretraining objectives, canonical models, and performance trade-offs.
   - Map real-world models: BERT, RoBERTa, DeBERTa, GPT-4, LLaMA-3, Mistral, T5, BART.
4. **Task-to-Architecture Decision Matrix**:
   - Interactive advisor recommending the optimal architecture per enterprise task (Classification, Generative Copilots, Translation, Summarization, Dense RAG Embeddings).
   - Provides architectural rationale, recommended open-weights models, and inference throughput profiles.
5. **Parametric Scaling & KV-Cache Calculator**:
   - Computes weight parameters across embeddings, attention, FFN, and normalization layers.
   - Calculates real-time Key-Value (KV) cache memory footprints across context window lengths.

---

## 🚀 Quick Start

### 1. Launch Web Application (Port 8135)
```bash
./run.sh
# Server starts on http://localhost:8135
```

### 2. Run Terminal CLI Demonstrations
```bash
# Run all interactive demonstrations
python demo_cli.py --all

# Trace custom text through Transformer block
python demo_cli.py --trace "Transformers power modern LLMs" --mask bidirectional

# Compare the 3 model families
python demo_cli.py --families

# Task-to-Architecture recommendation
python demo_cli.py --recommend "Customer support ticket sentiment classification"

# Parametric scaling calculation
python demo_cli.py --scaling
```

---

## 🛠️ API Reference

- `POST /api/trace-block`: Traces an input sentence through a full Transformer block with tensor shapes and attention maps.
- `GET /api/model-families`: Returns the comparative catalog of Encoder-Only, Decoder-Only, and Encoder-Decoder architectures.
- `POST /api/recommend-architecture`: Evaluates an NLP task and outputs recommended architecture and models.
- `POST /api/calculate-scaling`: Computes weight parameters, layer breakdowns, and KV-cache footprints.
- `GET /download/bundle.zip`: Downloads standalone project zip package.

---

## 📦 Directory Structure

```
Transformer_Studio_Live_Project/
├── app.py                      # FastAPI Application Server (Port 8135)
├── demo_cli.py                 # CLI Terminal Demonstration Script
├── run.sh                      # Application Launcher
├── README.md                   # Technical Documentation
├── requirements.txt            # Python Dependencies
├── transformer_engine/
│   ├── __init__.py
│   ├── block_tracer.py         # End-to-End Block Data Flow Tracer
│   ├── model_families.py       # BERT vs GPT vs T5 Catalog
│   ├── decision_engine.py      # Task-to-Architecture Decision Engine
│   └── scaling_calculator.py   # Parameter & KV-Cache Calculator
├── templates/
│   └── index.html              # Desktop-First Modern Web UI
└── static/
    ├── css/style.css           # Custom Glassmorphism Styles & Heatmaps
    └── js/main.js              # Interactive Frontend Controller
```
