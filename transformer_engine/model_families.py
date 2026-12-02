"""
The Three Transformer Model Families Catalog
In-depth comparison of Encoder-Only (BERT), Decoder-Only (GPT), and Encoder-Decoder (T5).
"""

from typing import Dict, Any, List


MODEL_FAMILIES_CATALOG = {
    "encoder_only": {
        "id": "encoder_only",
        "name": "Encoder-Only (Autoencoding)",
        "archetype": "BERT / RoBERTa / DeBERTa",
        "tagline": "Deep Bidirectional Context for Sequence Understanding",
        "attention_type": "Bidirectional (Unmasked)",
        "attention_description": "Every token attends to all tokens in the sequence simultaneously (left-to-right and right-to-left).",
        "mask_pattern": "Full Connectivity Matrix (all 1s)",
        "training_objective": "Masked Language Modeling (MLM: predict [MASK] tokens) + Next Sentence Prediction (NSP)",
        "canonical_models": [
            {"name": "BERT (Devlin et al., 2018)", "params": "110M / 340M", "focus": "Foundational bidirectional encoder"},
            {"name": "RoBERTa (Liu et al., 2019)", "params": "125M / 355M", "focus": "Optimized training without NSP, longer sequences"},
            {"name": "DeBERTa (He et al., 2021)", "params": "86M - 1.5B", "focus": "Disentangled attention (content vs relative position)"},
            {"name": "BGE / GTE (2023-2024)", "params": "110M / 335M", "focus": "State-of-the-art dense embedding extractors for RAG"}
        ],
        "strengths": [
            "Full bidirectional context captures nuanced syntax and semantic dependencies without blind spots.",
            "High computational efficiency for fixed-length sequence classification and embedding extraction.",
            "Produces superior token and sentence representations compared to causal decoders of equivalent parameter size."
        ],
        "limitations": [
            "Inefficient for open-ended autoregressive text generation (must re-mask repeatedly).",
            "Suffers from pretrain-finetune mismatch due to [MASK] tokens never appearing in real inference text."
        ],
        "best_for_tasks": [
            "Text Classification & Sentiment Analysis",
            "Named Entity Recognition (NER) & Token Classification",
            "Dense Sentence Vector Extraction for Semantic Search & RAG",
            "Cross-Encoder Re-Ranking & Passage Grounding"
        ]
    },
    "decoder_only": {
        "id": "decoder_only",
        "name": "Decoder-Only (Autoregressive)",
        "archetype": "GPT / LLaMA / Mistral / Gemma",
        "tagline": "Causal Autoregressive Token Generation & Emergent In-Context Reasoning",
        "attention_type": "Causal Masked Self-Attention",
        "attention_description": "Token at position t can only attend to previous tokens <= t. Future positions are masked with -infinity.",
        "mask_pattern": "Lower-Triangular Matrix (zeros above main diagonal)",
        "training_objective": "Causal Language Modeling (CLM: predict next token t+1 given prefix 1..t)",
        "canonical_models": [
            {"name": "GPT-2 / GPT-3 / GPT-4 (OpenAI)", "params": "124M - 1.8T (MoE)", "focus": "Pioneered in-context few-shot learning"},
            {"name": "LLaMA-3 (Meta)", "params": "8B / 70B / 405B", "focus": "Open-weights foundation model with Grouped-Query Attention"},
            {"name": "Mistral / Mixtral (Mistral AI)", "params": "7B / 8x7B (MoE)", "focus": "Sliding window attention and sparse mixture of experts"},
            {"name": "Gemma 2 (Google)", "params": "2B / 9B / 27B", "focus": "High parameter efficiency with alternating local/global attention"}
        ],
        "strengths": [
            "Natural alignment with real-world autoregressive text generation.",
            "Enables Key-Value (KV) Caching: past key and value vectors are cached across decoding steps, cutting inference compute from O(T^2) to O(T).",
            "Exhibits strong emergent capabilities at scale: zero-shot instruction following, multi-step Chain-of-Thought, and coding."
        ],
        "limitations": [
            "Unidirectional visibility: each token representation cannot look ahead at subsequent tokens.",
            "Slightly suboptimal for symmetric sequence classification or bidirectional token tagging."
        ],
        "best_for_tasks": [
            "Conversational Copilots & Chatbots",
            "Code Generation & Autonomous Software Engineering",
            "Complex Mathematical Reasoning & Chain-of-Thought Prompting",
            "Open-Ended Creative Writing & Role-Playing"
        ]
    },
    "encoder_decoder": {
        "id": "encoder_decoder",
        "name": "Encoder-Decoder (Sequence-to-Sequence)",
        "archetype": "T5 / BART / MarianMT",
        "tagline": "Explicit Decoupling of Input Comprehension and Target Generation",
        "attention_type": "Bidirectional in Encoder + Causal & Cross-Attention in Decoder",
        "attention_description": "Encoder uses unconstrained bidirectional attention. Decoder generates tokens autoregressively while attending to encoder outputs via cross-attention.",
        "mask_pattern": "Encoder: Full Matrix; Decoder Self-Attn: Lower-Triangular; Cross-Attn: Rectangular (Decoder Q x Encoder K,V)",
        "training_objective": "Span Infilling / Denoising (predict masked spans e.g. <extra_id_0>) + Target Sequence Reconstruction",
        "canonical_models": [
            {"name": "T5 / Flan-T5 (Raffel et al., 2019)", "params": "60M - 11B", "focus": "Framed all NLP tasks as text-to-text transformations"},
            {"name": "BART (Lewis et al., 2019)", "params": "140M / 400M", "focus": "Denoising autoencoder for sequence generation"},
            {"name": "MarianMT (Junczys-Dowmunt et al.)", "params": "70M", "focus": "High-throughput multilingual neural machine translation"}
        ],
        "strengths": [
            "Ideal for tasks where input text and output text have different lengths or distinct languages.",
            "The encoder forms a full bidirectional understanding of the prompt before the decoder starts emitting tokens.",
            "Parameter efficiency on structured sequence transformation tasks like machine translation."
        ],
        "limitations": [
            "Higher architectural complexity with two distinct stacks and cross-attention projection layers.",
            "Higher latency when processing long input contexts due to maintaining encoder states throughout decoding."
        ],
        "best_for_tasks": [
            "Neural Machine Translation (e.g. English -> German)",
            "Abstractive Document Summarization",
            "Text-to-SQL & Formal Language Translation",
            "Grammar Correction & Paraphrase Generation"
        ]
    }
}


def get_all_families_summary() -> Dict[str, Any]:
    return MODEL_FAMILIES_CATALOG
