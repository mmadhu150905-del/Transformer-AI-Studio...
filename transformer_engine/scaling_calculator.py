"""
Transformer Scaling, Parameter & KV-Cache Calculator
Computes exact weight parameters, inference memory, FLOPs, and KV-cache footprints.
"""

from typing import Dict, Any


MODEL_PRESET_CONFIGS = {
    "bert_base": {
        "name": "BERT-Base (Encoder)",
        "family": "Encoder-Only",
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "d_ff": 3072,
        "vocab_size": 30522,
        "context_len": 512,
        "precision_bytes": 2  # FP16
    },
    "gpt2_small": {
        "name": "GPT-2 Small (Decoder)",
        "family": "Decoder-Only",
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "d_ff": 3072,
        "vocab_size": 50257,
        "context_len": 1024,
        "precision_bytes": 2
    },
    "t5_base": {
        "name": "T5-Base (Encoder-Decoder)",
        "family": "Encoder-Decoder",
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,  # 12 in enc, 12 in dec
        "d_ff": 3072,
        "vocab_size": 32128,
        "context_len": 512,
        "precision_bytes": 2
    },
    "llama3_8b": {
        "name": "LLaMA-3 8B (Decoder)",
        "family": "Decoder-Only",
        "d_model": 4096,
        "n_heads": 32,
        "n_layers": 32,
        "d_ff": 14336,  # SwiGLU 3.5x
        "vocab_size": 128256,
        "context_len": 8192,
        "precision_bytes": 2
    }
}


class ScalingCalculator:
    """
    Computes parametric and computational metrics for arbitrary Transformer specifications.
    """
    def compute_stats(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        n_layers: int = 12,
        d_ff: int = 3072,
        vocab_size: int = 32000,
        context_len: int = 2048,
        precision_bytes: int = 2
    ) -> Dict[str, Any]:
        if d_model <= 0:
            raise ValueError("d_model must be greater than zero")
        if n_heads <= 0:
            raise ValueError("n_heads must be greater than zero")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_layers <= 0:
            raise ValueError("n_layers must be greater than zero")
        if d_ff <= 0:
            raise ValueError("d_ff must be greater than zero")
        if vocab_size <= 0:
            raise ValueError("vocab_size must be greater than zero")
        if context_len <= 0:
            raise ValueError("context_len must be greater than zero")
        if precision_bytes not in (2, 4):
            raise ValueError("precision_bytes must be 2 or 4")

        # 1. Embedding Layer
        emb_params = vocab_size * d_model

        # 2. Multi-Head Attention Weights Per Layer (W_q, W_k, W_v, W_o)
        attn_weights_per_layer = 4 * (d_model * d_model)

        # 3. Position-Wise FFN Weights Per Layer (W1: d_model -> d_ff, W2: d_ff -> d_model)
        ffn_weights_per_layer = 2 * (d_model * d_ff)

        # 4. Layer Normalization Parameters (2 norms per layer, gamma and beta: 2 * d_model)
        norm_params_per_layer = 4 * d_model

        # 5. Layer Total
        params_per_layer = attn_weights_per_layer + ffn_weights_per_layer + norm_params_per_layer
        total_layers_params = n_layers * params_per_layer

        # 6. LM Head (often weight-tied with embedding table, but counted here if decoupled)
        lm_head_params = vocab_size * d_model

        # 7. Total Model Weights
        total_params = emb_params + total_layers_params

        # 8. Memory Footprint for Weights (in MB and GB)
        weight_memory_mb = (total_params * precision_bytes) / (1024 * 1024)
        weight_memory_gb = weight_memory_mb / 1024

        # 9. KV-Cache Memory Calculation (Decoder-Only Autoregressive)
        # 2 tensors (Keys, Values) per layer * d_model * precision_bytes
        kv_cache_bytes_per_token = 2 * n_layers * d_model * precision_bytes
        kv_cache_mb_at_context = (kv_cache_bytes_per_token * context_len) / (1024 * 1024)

        # 10. Computational Complexity per Token (FLOPs estimate ~ 2 * params)
        flops_per_token = 2 * total_params

        return {
            "d_model": d_model,
            "n_heads": n_heads,
            "d_k": d_model // n_heads,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "vocab_size": vocab_size,
            "context_len": context_len,
            "precision": "FP16 / BF16 (2 bytes)" if precision_bytes == 2 else "FP32 (4 bytes)",
            "breakdown": {
                "total_parameters": total_params,
                "total_parameters_million": round(total_params / 1e6, 2),
                "total_parameters_billion": round(total_params / 1e9, 3),
                "embedding_params_million": round(emb_params / 1e6, 2),
                "layer_params_million": round(total_layers_params / 1e6, 2),
                "params_per_single_layer_million": round(params_per_layer / 1e6, 3),
                "attn_per_layer_million": round(attn_weights_per_layer / 1e6, 3),
                "ffn_per_layer_million": round(ffn_weights_per_layer / 1e6, 3)
            },
            "runtime_memory": {
                "weights_ram_gb": round(weight_memory_gb, 2),
                "kv_cache_bytes_per_token": kv_cache_bytes_per_token,
                "kv_cache_mb_full_context": round(kv_cache_mb_at_context, 2),
                "flops_per_token_giga": round(flops_per_token / 1e9, 2)
            }
        }


def get_preset_config(preset_key: str) -> Dict[str, Any]:
    return MODEL_PRESET_CONFIGS.get(preset_key, MODEL_PRESET_CONFIGS["bert_base"])
