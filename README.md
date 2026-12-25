# FDA Label RAG

[![CI](https://github.com/Shreyas-cpu/fda-label-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreyas-cpu/fda-label-rag/actions/workflows/ci.yml)

Ask a question about a prescription drug and get an answer built only from its public FDA label, with the source passage shown for each cited claim.

> **Not medical advice.** This is a software demo. Talk to a doctor or pharmacist about your medicines.

![Screenshot of a question about grapefruit juice and simvastatin, with cited label text](docs/screenshot.png)

## Run it

Needs Python 3.10 or newer. The label data for 45 drugs is included.

```bash
git clone https://github.com/Shreyas-cpu/fda-label-rag
cd fda-label-rag
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m fda_rag                                       # web app at http://127.0.0.1:8000
python -m fda_rag "Is lisinopril safe in pregnancy?"    # or ask in the terminal
```

The first run downloads a small embedding model (about 30 MB).

**For written answers, connect Claude:**

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Without it, the app still works and shows the most relevant label sentences word for word. With it, your question and the retrieved passages are sent to the Claude API, which is billed.

## How it works

```
openFDA API -> split by label section -> BM25 + embeddings -> Claude with citations -> answer + sources
```

| Step | File | What it does |
|---|---|---|
| Ingest | `fda_rag/ingest.py` | Picks one recent original-manufacturer label per drug where available and splits it into passages of about 160 words |
| Retrieve | `fda_rag/retrieve.py` | Recognises generic and brand names, then merges keyword and semantic rankings, with a boost for the section the question is about |
| Answer | `fda_rag/answer.py` | Sends the top 6 passages to Claude (`claude-opus-5-6`) with citations on, or quotes the label if Claude is unavailable |
| Serve | `fda_rag/app.py` | FastAPI and one plain HTML page |

Add more drugs by generic or brand name:

```bash
python -m fda_rag.ingest tirzepatide valsartan
```

## Results

`python eval.py` checks whether a passage containing the answer reaches the top results.

| Question set | Search | Hit@1 | Hit@3 | Hit@6 |
|---|---|---|---|---|
| Held-out (20) | BM25 only | 65% | 70% | 75% |
| Held-out (20) | Embeddings only | 70% | 85% | 85% |
| Held-out (20) | **Hybrid** | 65% | 80% | **95%** |
| Development (40) | **Hybrid** | 85% | 95% | 100% |

How to read these numbers:

- Search was tuned on the development questions, so the held-out rows are the fairer guide.
- The first held-out run scored 90% Hit@6. Its two misses exposed bugs in the label data (missing lactation text and brand names), and fixing those gave 95%. Search ranking was not changed.
- 20 questions is a small set, and one question moves the score by 5 points.
- This measures search only. The quality of Claude's written answers has not been evaluated.

## Limits

- One label per drug. A brand name points to a label with the same ingredient, which may be another manufacturer's version or a different release form.
- Some openFDA labels lack details. The Ozempic label here has no storage instructions, for example.
- Single-ingredient prescription labels only, in English.
- Labels change. Each source shows its label date and links to DailyMed; rerun `python -m fda_rag.ingest` to refresh.

## Next

- Evaluate Claude's answers for accuracy and correct citations
- Use label tables, which are currently skipped
- Host a public demo

## Tests and data

`pip install -e ".[dev]" && pytest` runs the tests, with Claude mocked. Label data comes from [openFDA](https://open.fda.gov/apis/drug/label/), which publishes it under [CC0 unless otherwise noted](https://open.fda.gov/license/). FDA does not endorse this project.
