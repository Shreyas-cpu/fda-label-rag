"""Hybrid retrieval: BM25 and static embeddings, merged by reciprocal rank."""
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .ingest import DATA

MODEL = "minishlab/potion-base-8M"  # about 30 MB, runs on CPU
STOP = set("""a an and are as at be been before by can could do does for from had has have how i if in
into is it its me my of on or should take taking tell than that the their them there these they this to
use used using was what when where which while who why will with would you your about drug medicine""".split())

# Everyday phrasing -> the label section that answers it.
INTENTS = [
    (r"how (does|do) .*\b(work|lower|prevent|reduce|treat)", "Mechanism of Action"),
    (r"used for|what does .* treat|approved for|indicat", "Indications and Usage"),
    (r"how (often|much|many)|\bdos(e|age|ing)\b|starting dose", "Dosage and Administration"),
    (r"boxed|black box", "Boxed Warning"),
    (r"pregnan", "Pregnancy"),
    (r"breast ?feed|nursing|lactat", "Lactation|Nursing Mothers"),
    (r"overdos|too much|poisoning", "Overdosage"),
    (r"interact|together with|combin", "Drug Interactions"),
    (r"side effect|adverse", "Adverse Reactions"),
    (r"\bstore\b|storage|refrigerat", "How Supplied and Storage|Storage and Handling"),
    (r"child|kids|pediatric", "Pediatric Use"),
    (r"elderly|older (adult|people|patient)|geriatric", "Geriatric Use"),
    (r"who should(n't| not)|contraindicat", "Contraindications"),
    (r"half-life|stay in the body|absorb|metaboli", "Pharmacokinetics"),
]


def tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 4:  # light stemming: plurals only
            w = re.sub(r"(ies|s)$", lambda m: "y" if m[0] == "ies" else "", w)
        out.append(w)
    return out


@lru_cache(1)
def _model():
    from model2vec import StaticModel
    return StaticModel.from_pretrained(MODEL)


def embed(texts):
    v = np.asarray(_model().encode(texts), dtype="float32")
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def embed_text(c):
    return f"{c['drug']} {c['section']}: {c['text']}"


class Index:
    def __init__(self, chunks, vectors):
        assert len(chunks) == len(vectors), "data files out of sync; run fda_rag.ingest"
        self.chunks, self.vectors = chunks, np.asarray(vectors, dtype="float32")
        self.drugs = defaultdict(list)
        self.alias = {}
        self.postings = defaultdict(list)
        lengths = np.zeros(len(chunks))
        for i, c in enumerate(chunks):
            self.drugs[c["drug"]].append(i)
            self.alias.update({a: c["drug"] for a in c["aliases"]})
            # the section title is repeated so that it outweighs passing mentions
            tf = Counter(tokens(f"{c['drug']} {c['section']} {c['section']} {c['text']}"))
            lengths[i] = sum(tf.values())
            for t, n in tf.items():
                self.postings[t].append((i, n))
        self.norm = 1.5 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1))

    @classmethod
    def load(cls):
        with (DATA / "chunks.jsonl").open() as f:
            chunks = [json.loads(line) for line in f]
        return cls(chunks, np.load(DATA / "vectors.npy"))

    def find_drugs(self, question):
        q = question.lower()
        hits = [(m.start(), d) for a, d in self.alias.items()
                if (m := re.search(rf"\b{re.escape(a)}\b", q))]
        return list(dict.fromkeys(d for _, d in sorted(hits)))

    def bm25(self, question):
        scores = np.zeros(len(self.chunks))
        for t in set(tokens(question)):
            post = self.postings.get(t)
            if not post:
                continue
            idx, tf = np.array(post).T
            idf = np.log(1 + (len(self.chunks) - len(idx) + 0.5) / (len(idx) + 0.5))
            scores[idx] += idf * tf * 2.5 / (tf + self.norm[idx])
        return scores

    def search(self, question, k=6, mode="hybrid"):
        """Top k chunks. Naming drugs limits the search to them, sharing k evenly."""
        named = self.find_drugs(question)[:k]
        topic = question.lower()
        for a in sorted(self.alias, key=len, reverse=True):  # the filter covers drug names
            if self.alias[a] in named:
                topic = re.sub(rf"\b{re.escape(a)}\b", " ", topic)
        wanted = {s for pat, names in INTENTS if re.search(pat, question.lower())
                  for s in names.split("|")} if mode == "hybrid" else set()
        ranked = []
        for drug in named or [None]:
            # with several drugs, look in each label for mentions of the others
            query = " ".join([topic, *(d for d in named if d != drug)])
            rankers = []
            if mode in ("hybrid", "bm25"):
                rankers.append((1.0, self.bm25(query)))
            if mode in ("hybrid", "dense"):
                rankers.append((0.5, self.vectors @ embed([query])[0]))
            pool = np.array(self.drugs[drug] if drug else range(len(self.chunks)))
            fused = np.zeros(len(pool))
            for weight, scores in rankers:
                order = np.argsort(-scores[pool], kind="stable")
                fused[order] += weight / (10 + np.arange(len(pool)))
            if wanted:
                fused += [0.05 * (self.chunks[i]["section"] in wanted) for i in pool]
            ranked.append(pool[np.argsort(-fused, kind="stable")][:k])
        merged = [r[i] for i in range(k) for r in ranked if i < len(r)][:k]
        return [self.chunks[i] for i in merged]
