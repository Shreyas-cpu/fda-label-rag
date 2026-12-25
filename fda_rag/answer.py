"""Answer a question from retrieved label passages, always with sources."""
import re
from functools import lru_cache

import anthropic

from .retrieve import Index, embed, tokens

MODEL = "claude-opus-5-6"
SYSTEM = """You answer questions about prescription drugs using only the FDA label excerpts provided.
- Cite the excerpts for every factual claim.
- If the excerpts do not answer the question, or cover a different drug than the one asked about, say so plainly and stop. Never fill gaps from general knowledge.
- Lead with the direct answer, in plain language, in under 150 words. Plain text, no markdown.
- Describe what the label says. Do not tell the reader to start, stop or change a medicine. If the question describes a possible emergency or overdose, first say to contact emergency services or poison control."""


@lru_cache(1)
def index():
    return Index.load()


def ask(question, k=6, llm=True):
    ix = index()
    sources = ix.search(question, k)
    note = "" if ix.find_drugs(question) else \
        "No indexed drug was recognised in this question, so all labels were searched. " \
        "The passages may be about other drugs."
    mode, segments = "extractive", None
    if llm:
        try:
            segments = _claude(question, sources)
            mode = "claude"
        except _Unavailable as e:
            note = f"{note} {e} Showing label text word for word instead.".strip()
    return {"question": question, "mode": mode, "note": note,
            "segments": segments or _extract(question, sources),
            "sources": [{key: c[key] for key in
                         ("drug", "product", "section", "manufacturer", "label_date", "url", "text")}
                        for c in sources]}


class _Unavailable(Exception):
    pass


@lru_cache(1)
def _client():
    return anthropic.Anthropic(timeout=60)


def _claude(question, sources):
    docs = [{"type": "document",
             "source": {"type": "text", "media_type": "text/plain", "data": c["text"]},
             "title": f"{c['drug']} label: {c['section']}",
             "citations": {"enabled": True}} for c in sources]
    try:
        r = _client().beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": [*docs, {"type": "text", "text": question}]}])
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        raise _Unavailable("The Claude credentials were rejected.")
    except anthropic.RateLimitError:
        raise _Unavailable("Claude is rate limited right now.")
    except anthropic.APIStatusError as e:
        raise _Unavailable(f"Claude returned an error ({e.status_code}).")
    except anthropic.APIConnectionError:
        raise _Unavailable("Claude could not be reached.")
    except (anthropic.AnthropicError, TypeError):  # the SDK found no credentials
        raise _Unavailable("No Claude API key is set.")
    if r.stop_reason != "end_turn":
        raise _Unavailable(f"Claude did not finish the answer ({r.stop_reason}).")
    return parse(r.content)


def parse(blocks):
    """Turn response blocks into [{text, cites: [{source, quote}]}]; source is 0-based."""
    return [{"text": b.text,
             "cites": [{"source": c.document_index, "quote": c.cited_text}
                       for c in (b.citations or [])]}
            for b in blocks if b.type == "text"]


def _extract(question, sources, n=3):
    """Keyless fallback: the label sentences closest to the question, unedited."""
    want = set(tokens(question)) - {t for c in sources for a in c["aliases"] for t in tokens(a)}
    found = []
    for i, c in enumerate(sources):
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z•(\d])", c["text"]):
            if 6 <= len(s.split()) <= 80:
                found.append((i, s))
    if not found:
        return [{"text": c["text"], "cites": [{"source": i, "quote": c["text"]}]}
                for i, c in enumerate(sources[:1])]
    sims = embed([s for _, s in found]) @ embed([question])[0]
    score = [sim + 0.5 * len(want & set(tokens(s))) / max(len(want), 1) - 0.03 * i
             for sim, (i, s) in zip(sims, found)]
    named = index().find_drugs(question)
    if len(named) > 1:  # prefer sentences that mention the other drug
        score = [x + any(d != sources[i]["drug"] and d in s.lower() for d in named)
                 for x, (i, s) in zip(score, found)]
    several = len({c["drug"] for c in sources}) > 1
    out, seen = [], set()
    for j in sorted(range(len(found)), key=lambda j: -score[j]):
        i, s = found[j]
        if s not in seen:
            seen.add(s)
            who = f"{sources[i]['drug'].capitalize()}: " if several else ""
            out.append({"text": f"{who}{s} ", "cites": [{"source": i, "quote": s}]})
        if len(out) == n:
            break
    return out
