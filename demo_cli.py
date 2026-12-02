"""
TransformerStudio AI - Terminal CLI Demonstration Script
Module 10: Transformer Architecture Deep Dive & Model Families (BERT, GPT, T5)
Usage:
    python demo_cli.py --all
    python demo_cli.py --trace "Transformers power modern LLMs"
    python demo_cli.py --families
    python demo_cli.py --recommend "Sentiment classification of support tickets"
    python demo_cli.py --scaling
"""

import sys
import argparse
from transformer_engine.block_tracer import TransformerBlockTracer
from transformer_engine.model_families import get_all_families_summary
from transformer_engine.decision_engine import ArchitectureDecisionEngine
from transformer_engine.scaling_calculator import ScalingCalculator, MODEL_PRESET_CONFIGS


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                  TRANSFORMERSTUDIO AI - TERMINAL CLI                 ║
║      Module 10: Transformer Architecture Deep Dive & Data Flow       ║
║     Encoder vs Decoder vs Encoder-Decoder Paradigms (BERT/GPT/T5)    ║
╚══════════════════════════════════════════════════════════════════════╝
""")


def demo_trace(tracer: TransformerBlockTracer, text: str, mask_type: str = "bidirectional"):
    print("=" * 72)
    print(f"  1. STEP-BY-STEP DATA FLOW TRACE THROUGH A TRANSFORMER BLOCK")
    print(f"  Input: \"{text}\" | Mask: {mask_type.capitalize()}")
    print("=" * 72)

    res = tracer.trace(text=text, mask_type=mask_type)
    print(f"Tokenized Sequence ({res['seq_len']} tokens): {res['tokens']}\n")
    print(f"{'Step':<4} | {'Operation':<35} | {'Tensor Shape':<24}")
    print("-" * 72)

    for s in res["steps"]:
        print(f"#{s['step']:<3} | {s['name']:<35} | {s['shape_label']:<24}")
        print(f"     Equation : {s['equation']}")
        print(f"     Concept  : {s['summary']}")
        print()


def demo_families():
    print("=" * 72)
    print("  2. THE THREE TRANSFORMER MODEL FAMILIES (BERT vs GPT vs T5)")
    print("=" * 72)

    catalog = get_all_families_summary()
    for key, f in catalog.items():
        print(f"\n▶ [{f['name'].upper()}] — Archetype: {f['archetype']}")
        print(f"  Tagline      : {f['tagline']}")
        print(f"  Attention    : {f['attention_type']}")
        print(f"  Mask Pattern : {f['mask_pattern']}")
        print(f"  Objective    : {f['training_objective']}")
        print("  Key Models   :")
        for m in f["canonical_models"]:
            print(f"    • {m['name']:<32} ({m['params']:<12}) : {m['focus']}")
        print("  Best For Tasks:")
        for t in f["best_for_tasks"]:
            print(f"    ✓ {t}")


def demo_recommend(decision_engine: ArchitectureDecisionEngine, task: str):
    print("=" * 72)
    print(f"  3. TASK-TO-ARCHITECTURE DECISION RECOMMENDATION")
    print(f"  Query Task: \"{task}\"")
    print("=" * 72)

    rec = decision_engine.evaluate_task(task)
    print(f"▶ Recommended Family : {rec['recommended_family']}")
    print(f"  Archetype Model    : {rec['archetype']}")
    print(f"  Attention Pattern  : {rec['attention_type']}")
    print(f"  Confidence Score   : {rec['confidence_score']}%")
    print(f"\n  Engineering Reason :\n  {rec['rationale']}\n")
    print("  Recommended Open-Source Models:")
    for m in rec["recommended_open_models"]:
        print(f"    • {m['name']:<35} ({m['params']:<6}) : {m['pros']}")
    print(f"\n  Inference Profile  : Latency {rec['inference_profile']['latency']} | Throughput {rec['inference_profile']['throughput']}")
    print()


def demo_scaling():
    print("=" * 72)
    print("  4. TRANSFORMER PARAMETER & KV-CACHE SCALING COMPARISON")
    print("=" * 72)

    calc = ScalingCalculator()
    print(f"{'Model Architecture':<24} | {'Total Params':<14} | {'Weights RAM':<12} | {'KV-Cache @ Context'}")
    print("-" * 72)

    for key, cfg in MODEL_PRESET_CONFIGS.items():
        stats = calc.compute_stats(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            d_ff=cfg["d_ff"],
            vocab_size=cfg["vocab_size"],
            context_len=cfg["context_len"]
        )
        print(f"{cfg['name']:<24} | {stats['breakdown']['total_parameters_million']:>8.1f} M     | {stats['runtime_memory']['weights_ram_gb']:>6.2f} GB   | {stats['runtime_memory']['kv_cache_mb_full_context']:>6.2f} MB ({cfg['context_len']} tokens)")
    print()


def main():
    parser = argparse.ArgumentParser(description="TransformerStudio AI - Terminal CLI")
    parser.add_argument("--all", action="store_true", help="Run all demonstrations")
    parser.add_argument("--trace", type=str, default="", help="Trace a custom sentence through Transformer block")
    parser.add_argument("--mask", type=str, default="bidirectional", help="Mask type: bidirectional or causal")
    parser.add_argument("--families", action="store_true", help="Show the 3 Transformer model families")
    parser.add_argument("--recommend", type=str, default="", help="Evaluate an NLP task and recommend architecture")
    parser.add_argument("--scaling", action="store_true", help="Run parameter and KV-cache scaling calculation")

    args = parser.parse_args()
    print_banner()

    tracer = TransformerBlockTracer(d_model=64, n_heads=4, d_ff=256)
    decision_engine = ArchitectureDecisionEngine()

    if args.all or len(sys.argv) == 1:
        demo_trace(tracer, "Transformers power modern LLMs", mask_type="bidirectional")
        demo_families()
        demo_recommend(decision_engine, "Customer sentiment classification and routing")
        demo_scaling()
        print("✅ All demonstrations completed successfully.")
        print("   Launch the Web UI on Port 8135: ./run.sh")
        return

    if args.trace:
        demo_trace(tracer, args.trace, mask_type=args.mask)

    if args.families:
        demo_families()

    if args.recommend:
        demo_recommend(decision_engine, args.recommend)

    if args.scaling:
        demo_scaling()


if __name__ == "__main__":
    main()
