"""
Transformer Block Data Flow Tracer
Traces tensor representations through every mathematical operation of a Transformer block.
"""

import math
import re
import hashlib
from typing import List, Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBlockTracer:
    """
    End-to-End Transformer Block Tracer.
    Computes exact tensor shapes, intermediate activations, attention matrices,
    and residual updates for arbitrary input sentences.
    """
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 256, vocab_size: int = 1000):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_ff = d_ff
        self.vocab_size = vocab_size

        torch.manual_seed(42)
        # Initialize deterministic projection weights
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.w_ff1 = nn.Linear(d_model, d_ff)
        self.w_ff2 = nn.Linear(d_ff, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r"\w+|[^\w\s]", text)
        return tokens if tokens else ["<empty>"]

    def _get_sinusoidal_pe(self, seq_len: int) -> torch.Tensor:
        pe = torch.zeros(seq_len, self.d_model)
        position = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # [1, seq_len, d_model]

    def trace(self, text: str, mask_type: str = "bidirectional") -> Dict[str, Any]:
        """
        Executes a step-by-step forward pass through the Transformer block,
        recording metadata, tensor shapes, and values at every transition.
        """
        tokens = self._tokenize(text)
        seq_len = len(tokens)
        steps = []

        # -------------------------------------------------------------
        # STEP 1: Input Tokens & Vocabulary Embedding Lookup
        # -------------------------------------------------------------
        # Generate deterministic synthetic token embeddings
        token_vecs = []
        for idx, tok in enumerate(tokens):
            seed = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "big")
            rng = np.random.RandomState(seed % 1000000)
            v = rng.randn(self.d_model).astype(np.float32) * 0.3
            token_vecs.append(v)
        raw_emb = torch.tensor(np.array([token_vecs]), dtype=torch.float32)  # [1, seq_len, d_model]

        steps.append({
            "step": 1,
            "name": "Token Embedding Lookup",
            "equation": "X_emb = EmbeddingTable[Token_IDs]",
            "shape": list(raw_emb.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "Discrete token indices are converted into continuous dense embedding vectors via lookup table.",
            "stats": self._get_stats(raw_emb),
            "tokens": tokens,
            "preview": raw_emb[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 2: Positional Encoding Injection
        # -------------------------------------------------------------
        pe = self._get_sinusoidal_pe(seq_len)
        x_with_pe = raw_emb + pe

        steps.append({
            "step": 2,
            "name": "Positional Encoding Injection",
            "equation": "X_0 = X_emb + PositionalEncoding",
            "shape": list(x_with_pe.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "Sinusoidal frequency encodings are added element-wise to provide permutation-equivariant attention with sequence order.",
            "stats": self._get_stats(x_with_pe),
            "pe_preview": pe[0, 0, :6].tolist(),
            "preview": x_with_pe[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 3: Pre-LayerNorm 1
        # -------------------------------------------------------------
        x_norm1 = self.norm1(x_with_pe)
        steps.append({
            "step": 3,
            "name": "Pre-LayerNorm 1",
            "equation": "X_norm1 = LayerNorm(X_0)",
            "shape": list(x_norm1.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "Pre-LN stabilizes training dynamics by zero-centering and scaling activations before self-attention.",
            "stats": self._get_stats(x_norm1),
            "preview": x_norm1[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 4: Query, Key, Value Projections & Multi-Head Reshape
        # -------------------------------------------------------------
        Q = self.w_q(x_norm1).view(1, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x_norm1).view(1, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x_norm1).view(1, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        steps.append({
            "step": 4,
            "name": "Q, K, V Linear Projections",
            "equation": "Q = X W_Q,  K = X W_K,  V = X W_V",
            "shape": list(Q.shape),
            "shape_label": f"[Batch=1, Heads={self.n_heads}, SeqLen={seq_len}, d_k={self.d_k}]",
            "summary": "Independent linear projections split representations into representation subspaces across attention heads.",
            "stats": {"Q_mean": float(Q.mean()), "K_mean": float(K.mean()), "V_mean": float(V.mean())},
            "preview": Q[0, 0, 0, :4].tolist()
        })

        # -------------------------------------------------------------
        # STEP 5: Scaled Dot-Product Attention Scores (QK^T / sqrt(d_k))
        # -------------------------------------------------------------
        raw_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask
        if mask_type == "causal":
            # Lower-triangular mask (Decoder / GPT)
            causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
            masked_scores = raw_scores.masked_fill(causal_mask == 0, -1e9)
        else:
            # Bidirectional (Encoder / BERT)
            masked_scores = raw_scores

        steps.append({
            "step": 5,
            "name": f"Scaled Dot-Product Scores ({mask_type.capitalize()} Mask)",
            "equation": f"Scores = (Q K^T) / √({self.d_k}) + Mask",
            "shape": list(masked_scores.shape),
            "shape_label": f"[Batch=1, Heads={self.n_heads}, SeqLen_Q={seq_len}, SeqLen_K={seq_len}]",
            "summary": "Computes similarity affinity between all query and key token pairs, divided by sqrt(d_k) to prevent gradient vanishing.",
            "stats": self._get_stats(masked_scores),
            "preview": masked_scores[0, 0].detach().cpu().numpy().tolist()
        })

        # -------------------------------------------------------------
        # STEP 6: Softmax Normalization & Value Aggregation
        # -------------------------------------------------------------
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_context = torch.matmul(attn_weights, V)  # [1, n_heads, seq_len, d_k]

        steps.append({
            "step": 6,
            "name": "Attention Softmax & Value Mixing",
            "equation": "AttnWeights = Softmax(Scores),  Context = AttnWeights · V",
            "shape": list(attn_context.shape),
            "shape_label": f"[Batch=1, Heads={self.n_heads}, SeqLen={seq_len}, d_k={self.d_k}]",
            "summary": "Row-wise softmax produces probability weights that blend Value vectors into contextualized representations.",
            "stats": self._get_stats(attn_context),
            "attention_matrix_head_0": attn_weights[0, 0].detach().cpu().numpy().tolist()
        })

        # -------------------------------------------------------------
        # STEP 7: Head Concatenation, Output Projection & Residual 1
        # -------------------------------------------------------------
        concat_context = attn_context.transpose(1, 2).contiguous().view(1, seq_len, self.d_model)
        attn_projected = self.w_o(concat_context)
        x_residual_1 = x_with_pe + attn_projected

        steps.append({
            "step": 7,
            "name": "Output Projection & Residual Highway 1",
            "equation": "X_mid = X_0 + MultiHeadOutput · W_O",
            "shape": list(x_residual_1.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "All attention heads are concatenated and linearly projected, then added back to X_0 via the residual skip connection.",
            "stats": self._get_stats(x_residual_1),
            "preview": x_residual_1[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 8: Pre-LayerNorm 2
        # -------------------------------------------------------------
        x_norm2 = self.norm2(x_residual_1)

        steps.append({
            "step": 8,
            "name": "Pre-LayerNorm 2",
            "equation": "X_norm2 = LayerNorm(X_mid)",
            "shape": list(x_norm2.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "Second normalization stage stabilizes activations prior to entry into the non-linear feed-forward network.",
            "stats": self._get_stats(x_norm2),
            "preview": x_norm2[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 9: Position-Wise Feed-Forward Network (FFN)
        # -------------------------------------------------------------
        ffn_h = F.gelu(self.w_ff1(x_norm2))
        ffn_out = self.w_ff2(ffn_h)

        steps.append({
            "step": 9,
            "name": "Position-Wise Feed-Forward Network (FFN)",
            "equation": "FFN(x) = GELU(x W_1 + b_1) W_2 + b_2",
            "shape": list(ffn_out.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}] (Hidden Expansion: {self.d_ff})",
            "summary": "Applies position-wise non-linear multi-layer perceptron with 4x dimension expansion for factual memorization.",
            "stats": self._get_stats(ffn_out),
            "preview": ffn_out[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 10: Residual Highway 2 & Block Output
        # -------------------------------------------------------------
        x_block_out = x_residual_1 + ffn_out

        steps.append({
            "step": 10,
            "name": "Residual Highway 2 (Block Output)",
            "equation": "X_out = X_mid + FFN(X_norm2)",
            "shape": list(x_block_out.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, d_model={self.d_model}]",
            "summary": "Final residual addition merges the FFN transformation with the intermediate stream, outputting the block tensor.",
            "stats": self._get_stats(x_block_out),
            "preview": x_block_out[0, 0, :6].tolist()
        })

        # -------------------------------------------------------------
        # STEP 11: Language Modeling Output Head (Logits)
        # -------------------------------------------------------------
        x_final = self.final_norm(x_block_out)
        logits = self.lm_head(x_final)

        steps.append({
            "step": 11,
            "name": "LM Head Vocabulary Projection",
            "equation": "Logits = X_final · W_vocab^T",
            "shape": list(logits.shape),
            "shape_label": f"[Batch=1, SeqLen={seq_len}, VocabSize={self.vocab_size}]",
            "summary": "Projects final hidden states to unnormalized vocabulary logits for next-token prediction or classification.",
            "stats": self._get_stats(logits),
            "top_token_id": int(logits[0, -1].argmax().item())
        })

        return {
            "tokens": tokens,
            "seq_len": seq_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_k": self.d_k,
            "d_ff": self.d_ff,
            "mask_type": mask_type,
            "steps": steps,
            "attention_maps": [attn_weights[0, h].detach().cpu().numpy().tolist() for h in range(self.n_heads)]
        }

    def _get_stats(self, t: torch.Tensor) -> Dict[str, float]:
        return {
            "mean": round(float(t.mean().item()), 4),
            "std": round(float(t.std().item()), 4),
            "min": round(float(t.min().item()), 4),
            "max": round(float(t.max().item()), 4)
        }
