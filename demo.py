"""Stand-alone entry point for the "Prompt or Train?" project (CS 6120, Group 115).

Three ways to use it, all from the project folder after `bash setup_demo.sh` (or
`pip install -r requirements-demo.txt`):

    python demo.py                      # open the interactive demo in the browser (Gradio)
    python demo.py --summary            # print the results table in the terminal (no browser)
    python demo.py --text "Naloxone reversed the clonidine-induced hypotension."
                                        # find chemicals and diseases with the local LLMs (Ollama)

The results table and the browser demo read the saved prediction files in results/predictions/,
so they work offline with no model installed. --text needs Ollama running with at least one of
the project's models pulled (see DEMO.md); --models picks which ones.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))   # make `src` and `app` importable from any working directory


def print_summary():
    """Print every headline model's scores on the test sentences all of them completed."""
    from app import results as R

    ids = R.headline_ids()
    n = R.common_prefix(ids)
    rows = R.summary_rows(ids, n)
    print(f"BC5CDR test, first {n:,} of 5,865 sentences (the same sentences for every model)\n")
    header = f"{'model':<52} {'family':<11} {'strict F1':>9} {'Chem F1':>8} {'Dis F1':>7} {'ms/sent':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        ms = r["latency_ms"]
        print(f"{r['name']:<52.52} {r['family']:<11} {r['strict_f1']:>9.3f} {r['chem_f1']:>8.3f} "
              f"{r['dis_f1']:>7.3f} {ms if ms is None else round(ms, 1):>9}")
    print("\nFull-test-set numbers, cost and the learning curve: python demo.py (Results tab) or the report.")


def run_text(text, wanted):
    """Run the available local LLMs (and an encoder checkpoint, if present) on one text."""
    from app import live

    tokens = [t for t, _, _ in live.tokenize(text)]
    models = live.available_models()          # [(label, key)] for models that can run right now
    if wanted:
        models = [(label, key) for label, key in models if any(w.lower() in label.lower() for w in wanted)]
    if not models:
        print("No model is ready to run live. Start Ollama and pull a model, e.g.\n"
              "    ollama pull llama3.1:8b\n"
              "then try again (see DEMO.md). `python demo.py --summary` works without any model.")
        return 1
    print(f"Text: {text}\n")
    for label, key in models:
        try:
            spans, ms, note = live.run_live(key, tokens)
        except Exception as err:          # one failing model should not stop the others
            print(f"{label}: failed ({err})\n")
            continue
        found = ", ".join(f"{' '.join(tokens[a:b])} [{t}]" for t, a, b in sorted(spans, key=lambda s: s[1]))
        print(f"{label}  ({ms:,.0f} ms){'  ' + note if note else ''}")
        print(f"    {found or 'no entities found'}\n")
    return 0


def main():
    """Parse arguments and dispatch to the browser demo, the summary table or the text mode."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", action="store_true", help="print the results table and exit")
    parser.add_argument("--text", help="find entities in this text with the local models and exit")
    parser.add_argument("--models", nargs="*", default=None,
                        help="with --text: only models whose name contains one of these, e.g. llama gemma")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return 0
    if args.text:
        return run_text(args.text, args.models)
    try:
        from app.main import main as launch
    except ImportError as err:
        print(f"Missing a package ({err.name}). Run `bash setup_demo.sh` or "
              "`pip install -r requirements-demo.txt` first.")
        return 1
    launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
