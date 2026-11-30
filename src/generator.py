"""Answer generation. Providers: extractive (no LLM), Anthropic API, or a local Ollama model."""
import json
import re
import urllib.request

from . import config

SYSTEM_PROMPT = (
    "You are an HR policy assistant. Answer ONLY from the numbered context passages. "
    "Cite every claim with the passage number in square brackets, like [1]. "
    "If the passages do not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE. "
    "Do not use outside knowledge. Keep the answer short and factual."
)


def build_prompt(question, hits):
    context = "\n\n".join(f"[{i}] ({c.source} - {c.section})\n{c.text}" for i, (c, _) in enumerate(hits, 1))
    return f"Context passages:\n{context}\n\nQuestion: {question}\nAnswer:"


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def extractive_answer(question, hits):
    """No-LLM fallback: return the sentences of the top passages that best overlap the question."""
    q = _tokens(question) - {"the", "a", "an", "is", "are", "of", "to", "for", "what", "how", "do", "i", "my", "can", "does", "in"}
    scored = []
    for rank, (chunk, _) in enumerate(hits, 1):
        body = chunk.text.split(". ", 1)[-1]  # drop the "title | section." prefix
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            overlap = len(q & _tokens(sentence))
            if overlap:
                scored.append((overlap, -rank, sentence.strip(), rank))
    scored.sort(reverse=True)
    top = scored[:2]
    if not top:
        return "INSUFFICIENT_EVIDENCE"
    return " ".join(f"{s} [{r}]" for _, _, s, r in top)


def _anthropic(question, hits):
    import anthropic  # lazy import so the project also runs without the package
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    msg = client.messages.create(model=config.ANTHROPIC_MODEL, max_tokens=400, temperature=0,
                                 system=SYSTEM_PROMPT,
                                 messages=[{"role": "user", "content": build_prompt(question, hits)}])
    return msg.content[0].text.strip()


def _ollama(question, hits):
    payload = json.dumps({"model": config.OLLAMA_MODEL, "stream": False,
                          "options": {"temperature": 0},
                          "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                       {"role": "user", "content": build_prompt(question, hits)}]}).encode()
    req = urllib.request.Request(f"{config.OLLAMA_URL}/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


def generate(question, hits, provider=None):
    provider = provider or config.LLM_PROVIDER
    try:
        if provider == "anthropic":
            if not config.ANTHROPIC_API_KEY:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            return _anthropic(question, hits), "anthropic"
        if provider == "ollama":
            return _ollama(question, hits), "ollama"
    except Exception as exc:  # network/API problems must not crash the app
        print(f"[warn] LLM call failed ({type(exc).__name__}: {exc}); using extractive answer.")
    return extractive_answer(question, hits), "extractive"
