"""
Task-to-Architecture Decision Engine
Evaluates enterprise NLP requirements and recommends the optimal Transformer model family.
"""

from typing import Dict, Any, List


PRESET_TASKS = [
    {
        "id": "sentiment_classification",
        "name": "Customer Sentiment Classification",
        "category": "Classification",
        "description": "Analyze incoming customer support tickets and assign positive, neutral, or negative labels."
    },
    {
        "id": "coding_copilot",
        "name": "Real-Time Coding & Autocomplete Copilot",
        "category": "Generation",
        "description": "Suggest Python / TypeScript code snippets and debug functions interactively in an IDE."
    },
    {
        "id": "document_summarization",
        "name": "Clinical / Legal Document Summarization",
        "category": "Sequence-to-Sequence",
        "description": "Transform 20-page technical or clinical reports into executive bullet-point summaries."
    },
    {
        "id": "dense_embedding_rag",
        "name": "Dense Vector Embedding for RAG",
        "category": "Representation",
        "description": "Index enterprise knowledge base chunks into PGVector / vector database for semantic similarity search."
    },
    {
        "id": "machine_translation",
        "name": "Multilingual Neural Machine Translation",
        "category": "Sequence-to-Sequence",
        "description": "Translate user queries and knowledge base articles between English, French, and Japanese."
    },
    {
        "id": "conversational_reasoning",
        "name": "Autonomous Agent Multi-Step Reasoning",
        "category": "Reasoning & Agentic",
        "description": "Multi-turn autonomous copilot with Chain-of-Thought reasoning, tool calling, and planning."
    }
]


class ArchitectureDecisionEngine:
    """
    Production Decision Engine: Maps tasks to Encoder-Only, Decoder-Only, or Encoder-Decoder.
    """
    def evaluate_task(self, task_description: str) -> Dict[str, Any]:
        task = task_description.lower()

        # 1. Understanding / Classification / Extraction / Embeddings
        if any(w in task for w in ["classif", "sentiment", "ner", "named entity", "extract", "embedding", "search", "rerank", "toxic", "tagging", "intent"]):
            return {
                "task": task_description,
                "recommended_family": "Encoder-Only (Autoencoding)",
                "archetype": "BERT / RoBERTa / DeBERTa",
                "attention_type": "Bidirectional (Full Context)",
                "mask_type": "None (Full Matrix)",
                "confidence_score": 98,
                "rationale": "Encoder-only architectures process all tokens simultaneously with bidirectional self-attention. This provides superior contextual representation without wasting computational bandwidth generating autoregressive tokens one-by-one.",
                "recommended_open_models": [
                    {"name": "microsoft/deberta-v3-large", "params": "435M", "pros": "Disentangled attention, state-of-the-art on GLUE/SuperGLUE"},
                    {"name": "BAAI/bge-large-en-v1.5", "params": "335M", "pros": "Top-tier dense retrieval and sentence embeddings for RAG"},
                    {"name": "roberta-base", "params": "125M", "pros": "Fast, lightweight CPU/GPU inference with sub-10ms latency"}
                ],
                "inference_profile": {
                    "throughput": "Ultra-High (>1000 requests/sec with batching)",
                    "latency": "< 15 ms (p95)",
                    "memory_footprint": "Low (< 1.5 GB VRAM)"
                }
            }

        # 2. Sequence Transformation / Translation / Summarization
        elif any(w in task for w in ["translat", "summariz", "rewrite", "text-to-sql", "sql", "paraphrase", "seq2seq"]):
            return {
                "task": task_description,
                "recommended_family": "Encoder-Decoder (Sequence-to-Sequence)",
                "archetype": "T5 / BART / MarianMT",
                "attention_type": "Bidirectional Encoder + Causal & Cross-Attention Decoder",
                "mask_type": "Encoder: Unmasked; Decoder: Causal + Cross",
                "confidence_score": 94,
                "rationale": "Encoder-Decoder models decouple input comprehension from target generation. The bidirectional encoder thoroughly digests the source prompt, while the autoregressive decoder synthesizes the translated or summarized output using cross-attention.",
                "recommended_open_models": [
                    {"name": "google/flan-t5-large", "params": "780M", "pros": "Instruction-tuned on 1,000+ tasks, strong zero-shot performance"},
                    {"name": "facebook/bart-large-cnn", "params": "400M", "pros": "Optimized specifically for abstractive document summarization"},
                    {"name": "Helsinki-NLP/opus-mt", "params": "77M", "pros": "Dedicated high-speed multilingual translation microservices"}
                ],
                "inference_profile": {
                    "throughput": "Moderate (50-200 requests/sec)",
                    "latency": "50 - 250 ms (p95)",
                    "memory_footprint": "Medium (2 - 4 GB VRAM)"
                }
            }

        # 3. Open-Ended Generation / Reasoning / Coding / Agentic Copilots
        else:
            return {
                "task": task_description,
                "recommended_family": "Decoder-Only (Autoregressive)",
                "archetype": "GPT / LLaMA / Mistral / Gemma",
                "attention_type": "Causal Masked Self-Attention",
                "mask_type": "Lower-Triangular (No-Peek Causal Mask)",
                "confidence_score": 96,
                "rationale": "Decoder-only models are the standard for modern generative LLMs. They leverage efficient Key-Value (KV) caching, scale reliably across billions of parameters, and exhibit emergent in-context learning and multi-step reasoning capabilities.",
                "recommended_open_models": [
                    {"name": "meta-llama/Meta-Llama-3-8B-Instruct", "params": "8B", "pros": "Leading open-weights instruction model with Grouped-Query Attention"},
                    {"name": "mistralai/Mistral-7B-Instruct-v0.3", "params": "7B", "pros": "High reasoning throughput, 32k context window, function calling"},
                    {"name": "google/gemma-2-9b-it", "params": "9B", "pros": "Sliding window attention with exceptional knowledge benchmark scores"}
                ],
                "inference_profile": {
                    "throughput": "Variable (streaming token-by-token emission)",
                    "latency": "20 - 45 ms TTFT (Time-To-First-Token)",
                    "memory_footprint": "High (8 - 18 GB VRAM for 8B model in FP16/INT4)"
                }
            }


def get_preset_tasks() -> List[Dict[str, Any]]:
    return PRESET_TASKS
