# FDA Label RAG

Ask a question about a prescription drug and get an answer built only from its public FDA label, with the exact source passage shown for every claim.

> **Status:** in progress. Code and measured results are being added.

> **Not medical advice.** This is a software demo. Talk to a doctor or pharmacist about your medicines.

## How it works

```
openFDA API -> clean + split by label section -> BM25 + semantic search -> Claude with citations -> answer + sources
```

1. **Ingest**: downloads public drug labels from [openFDA](https://open.fda.gov/apis/drug/label/) and splits them by section (warnings, interactions, dosage and so on).
2. **Retrieve**: combines keyword search (BM25) with small, CPU-only text embeddings.
3. **Answer**: Claude answers using only the retrieved passages, through the API's citations feature.
4. **No API key?** The app still runs and shows the most relevant label sentences word for word.

## Data

Labels come from openFDA. Each source links to the matching label on DailyMed.
