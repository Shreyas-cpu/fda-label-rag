"""python -m fda_rag "question"   ask in the terminal
python -m fda_rag              start the web app"""
import sys

if len(sys.argv) > 1:
    from .answer import ask
    r = ask(" ".join(sys.argv[1:]))
    if r["note"]:
        print(f"({r['note']})\n")
    for s in r["segments"]:
        refs = sorted({c["source"] + 1 for c in s["cites"]})
        print(s["text"].rstrip(" ") + "".join(f" [{n}]" for n in refs), end=" ")
    print("\n\nSources")
    for i, c in enumerate(r["sources"], 1):
        print(f"[{i}] {c['product']}, {c['section']} ({c['manufacturer']}, {c['label_date']})\n    {c['url']}")
else:
    import uvicorn
    uvicorn.run("fda_rag.app:app", host="127.0.0.1", port=8000)
