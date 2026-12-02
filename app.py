"""
TransformerStudio AI - Application Server
Port: 8135
Interactive Platform for Transformer Architecture Deep Dive, Block Data Flow Tracing & Model Families
"""

import os
import json
import zipfile
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from transformer_engine.block_tracer import TransformerBlockTracer
from transformer_engine.model_families import get_all_families_summary
from transformer_engine.decision_engine import ArchitectureDecisionEngine, get_preset_tasks
from transformer_engine.scaling_calculator import ScalingCalculator, MODEL_PRESET_CONFIGS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
    title="TransformerStudio AI — Architecture Deep Dive & Model Families",
    description="Interactive platform for tracing data through Transformer blocks and mapping BERT/GPT/T5 architectures",
    version="1.0.0"
)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Initialize engines
tracer = TransformerBlockTracer(d_model=64, n_heads=4, d_ff=256, vocab_size=1000)
decision_engine = ArchitectureDecisionEngine()
scaling_calc = ScalingCalculator()


# Pydantic Schemas
class TraceRequest(BaseModel):
    text: str = Field(
        "Transformers power modern LLMs",
        json_schema_extra={"example": "Transformers power modern LLMs"}
    )
    mask_type: str = Field(
        "bidirectional",
        json_schema_extra={"example": "bidirectional"}
    )  # bidirectional or causal


class DecisionRequest(BaseModel):
    task: str = Field(
        ...,
        json_schema_extra={"example": "Customer sentiment classification and routing"}
    )


class ScalingRequest(BaseModel):
    preset: Optional[str] = None
    d_model: int = Field(768, gt=0)
    n_heads: int = Field(12, gt=0)
    n_layers: int = Field(12, gt=0)
    d_ff: int = Field(3072, gt=0)
    vocab_size: int = Field(32000, gt=0)
    context_len: int = Field(2048, gt=0)


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    idx_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>TransformerStudio AI is Loading...</h1>")


@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "port": 8135,
        "engine": "TransformerStudio AI",
        "modules": [
            "Transformer Block Data Flow Tracer",
            "Multi-Head Attention Visualizer",
            "Model Families Catalog (BERT vs GPT vs T5)",
            "Task-to-Architecture Decision Engine",
            "Parametric Scaling & KV-Cache Calculator"
        ]
    }


@app.post("/api/trace-block")
async def trace_block(req: TraceRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty")

    mask_type = req.mask_type.lower()
    if mask_type not in ["bidirectional", "causal"]:
        mask_type = "bidirectional"

    trace_results = tracer.trace(text=text, mask_type=mask_type)
    return trace_results


@app.get("/api/model-families")
async def get_model_families():
    return get_all_families_summary()


@app.get("/api/preset-tasks")
async def get_task_presets():
    return get_preset_tasks()


@app.post("/api/recommend-architecture")
async def recommend_architecture(req: DecisionRequest):
    task = req.task.strip()
    if not task:
        raise HTTPException(status_code=400, detail="Task description cannot be empty")
    recommendation = decision_engine.evaluate_task(task)
    return recommendation


@app.post("/api/calculate-scaling")
async def calculate_scaling(req: ScalingRequest):
    if req.preset and req.preset in MODEL_PRESET_CONFIGS:
        cfg = MODEL_PRESET_CONFIGS[req.preset]
        return scaling_calc.compute_stats(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            d_ff=cfg["d_ff"],
            vocab_size=cfg["vocab_size"],
            context_len=cfg["context_len"],
            precision_bytes=cfg["precision_bytes"]
        )
    else:
        return scaling_calc.compute_stats(
            d_model=req.d_model,
            n_heads=req.n_heads,
            n_layers=req.n_layers,
            d_ff=req.d_ff,
            vocab_size=req.vocab_size,
            context_len=req.context_len,
            precision_bytes=2
        )


@app.get("/download/bundle.zip")
async def download_bundle():
    zip_path = os.path.join(os.path.dirname(BASE_DIR), "Transformer_Studio_Project_Bundle.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for root, dirs, files in os.walk(BASE_DIR):
            if "__pycache__" in root or ".git" in root:
                continue
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, BASE_DIR)
                zip_file.write(full_p, os.path.join("Transformer_Studio_Live_Project", rel_p))

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="Transformer_Studio_Project_Bundle.zip"
    )


if __name__ == "__main__":
    import uvicorn
    print("Launching TransformerStudio AI on http://localhost:8135")
    uvicorn.run(app, host="0.0.0.0", port=8135)
