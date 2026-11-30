"""Command-line demo:  python -m src.cli "How many casual leaves do I get?"   (or run without args for a chat loop)"""
import sys
from .rag import RagPipeline


def show(result):
    print(f"\nQ: {result.question}\nA: {result.answer}")
    print(f"   [{'ABSTAINED' if result.abstained else 'ANSWERED'} | {result.reason} | generator={result.provider}]")
    if not result.abstained:
        for i, (chunk, score) in enumerate(result.evidence, 1):
            print(f"   [{i}] {chunk.source} > {chunk.section}  (score {score:.2f})")


def main():
    rag = RagPipeline()
    print(f"Indexed {len(rag.chunks)} chunks using the '{rag.embedder.name}' embedder.")
    if len(sys.argv) > 1:
        show(rag.ask(" ".join(sys.argv[1:])))
        return
    while True:
        try:
            q = input("\nAsk an HR question (blank to quit): ").strip()
        except EOFError:
            break
        if not q:
            break
        show(rag.ask(q))


if __name__ == "__main__":
    main()
