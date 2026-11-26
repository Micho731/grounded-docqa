"""Command line:  python -m docqa "How long does charging take?"  [--strategy hybrid] [--json]"""
import argparse
import json
from .pipeline import DocQA


def main():
    ap = argparse.ArgumentParser(prog="docqa")
    ap.add_argument("question")
    ap.add_argument("--strategy", default="hybrid")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    qa = DocQA()
    qa.llm.check_model()
    ans = qa.ask(a.question, a.strategy)
    if a.json:
        print(json.dumps(ans.as_dict(), indent=2, ensure_ascii=False))
        return
    print(f"[{ans.status}, confidence {ans.confidence}]  {ans.answer}")
    if ans.conflicts:
        print(f"Conflict: {ans.conflicts}")
    for c in ans.citations:
        print(f"  [{c['id']}] {c['doc']} > {c['section']}: \"{c['quote']}\"")
    u = ans.usage
    print(f"{u['calls']} model calls, {u['input_tokens']} in / {u['output_tokens']} out tokens, {ans.seconds:.2f} s")


if __name__ == "__main__":
    main()
