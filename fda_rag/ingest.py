"""Download labels from openFDA and split them into section-level chunks.

python -m fda_rag.ingest            rebuild the default set
python -m fda_rag.ingest ozempic    add or refresh drugs, by generic or brand name
"""
import gzip
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
API = "https://api.fda.gov/drug/label.json"

DRUGS = """metformin atorvastatin simvastatin rosuvastatin lisinopril losartan amlodipine
metoprolol carvedilol hydrochlorothiazide furosemide spironolactone warfarin apixaban
rivaroxaban clopidogrel digoxin amiodarone levothyroxine glipizide sitagliptin
empagliflozin ozempic sertraline fluoxetine escitalopram bupropion lithium
quetiapine lamotrigine gabapentin alprazolam tramadol oxycodone ibuprofen celecoxib
prednisone methotrexate amoxicillin azithromycin ciprofloxacin omeprazole montelukast
sildenafil isotretinoin""".split()

# Well-known brands whose labels openFDA may not return for the generic name.
BRANDS = {
    "metformin": ["glucophage"], "atorvastatin": ["lipitor"], "simvastatin": ["zocor"],
    "lisinopril": ["zestril", "prinivil"], "losartan": ["cozaar"], "amlodipine": ["norvasc"],
    "metoprolol": ["lopressor", "toprol"], "warfarin": ["coumadin"], "clopidogrel": ["plavix"],
    "glipizide": ["glucotrol"], "sertraline": ["zoloft"], "fluoxetine": ["prozac"],
    "bupropion": ["wellbutrin", "zyban"], "lithium": ["lithobid"], "gabapentin": ["neurontin"],
    "tramadol": ["ultram"], "oxycodone": ["oxycontin", "roxicodone"], "lamotrigine": ["lamictal"],
    "ibuprofen": ["advil", "motrin"], "omeprazole": ["prilosec"], "ciprofloxacin": ["cipro"],
    "azithromycin": ["zithromax", "z-pak"], "amoxicillin": ["amoxil"], "rosuvastatin": ["crestor"],
    "carvedilol": ["coreg"], "furosemide": ["lasix"], "spironolactone": ["aldactone"],
    "apixaban": ["eliquis"], "rivaroxaban": ["xarelto"], "digoxin": ["lanoxin"],
    "amiodarone": ["pacerone"], "levothyroxine": ["synthroid"], "sitagliptin": ["januvia"],
    "empagliflozin": ["jardiance"], "escitalopram": ["lexapro"], "quetiapine": ["seroquel"],
    "alprazolam": ["xanax"], "celecoxib": ["celebrex"], "montelukast": ["singulair"],
    "sildenafil": ["viagra"], "isotretinoin": ["accutane"],
}

# Child sections are listed instead of their parents, whose text repeats them.
SECTIONS = {
    "boxed_warning": "Boxed Warning",
    "indications_and_usage": "Indications and Usage",
    "dosage_and_administration": "Dosage and Administration",
    "contraindications": "Contraindications",
    "warnings_and_cautions": "Warnings and Precautions",
    "warnings": "Warnings",
    "precautions": "Precautions",
    "adverse_reactions": "Adverse Reactions",
    "drug_interactions": "Drug Interactions",
    "pregnancy": "Pregnancy",
    "lactation": "Lactation",
    "nursing_mothers": "Nursing Mothers",
    "pediatric_use": "Pediatric Use",
    "geriatric_use": "Geriatric Use",
    "overdosage": "Overdosage",
    "mechanism_of_action": "Mechanism of Action",
    "pharmacokinetics": "Pharmacokinetics",
    "how_supplied": "How Supplied and Storage",
    "storage_and_handling": "Storage and Handling",
    "information_for_patients": "Patient Counseling Information",
}


def split_text(text, size=160, overlap=1):
    """Pack whole sentences into chunks of about `size` words."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = []
    for s in re.split(r"(?<=[.;:])\s+(?=[A-Z•(\d])", text):
        words = s.split()  # tables can be one enormous "sentence"
        sentences += [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    chunks, cur = [], []
    for s in sentences:
        if cur and sum(len(x.split()) for x in cur) + len(s.split()) > size:
            chunks.append(" ".join(cur))
            tail = cur[-overlap:]
            cur = tail if len(" ".join(tail).split()) < size // 4 else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def fetch(name):
    """Return the newest near-complete single-ingredient prescription label for a drug."""
    q = f'(openfda.generic_name:"{name}" OR openfda.brand_name:"{name}")' \
        ' AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"'
    url = API + "?" + urllib.parse.urlencode({"search": q, "limit": 50})
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})  # 10x smaller
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            results = json.loads(body)["results"]
    except urllib.error.HTTPError as e:
        if e.code == 404:  # openFDA's "no matches"
            return None
        raise
    single = [r for r in results if len(r["openfda"].get("substance_name", [])) == 1]
    if not single:
        return None
    oral = [r for r in single if "ORAL" in r["openfda"].get("route", [])] or single
    # repackagers often cut storage and other details, so prefer the original label
    oral = [r for r in oral if r["openfda"].get("is_original_packager")] or oral
    count = [sum(s in r for s in SECTIONS) for r in oral]
    # newest label among those missing at most two sections
    best = max((r for r, n in zip(oral, count) if n >= max(count) - 2),
               key=lambda r: r["effective_time"])
    substance = best["openfda"]["substance_name"]
    names = {name.lower(), *BRANDS.get(name.lower(), [])}
    for r in single:
        if r["openfda"]["substance_name"] == substance and \
                r["openfda"].get("route") == best["openfda"].get("route"):
            names |= {b.lower() for b in r["openfda"].get("brand_name", [])}
    generic = substance[0].split()[0].lower()
    if name.lower() in substance[0].lower():
        generic = name.lower()
    # "metformin er" and similar add nothing over the generic name itself
    aliases = sorted({generic} | {n for n in names if generic not in n})
    return {"drug": generic, "aliases": aliases, "label": best}


def add_lactation(label):
    """Newer labels often carry lactation text only inside the parent section 8."""
    if "lactation" in label or "nursing_mothers" in label:
        return label
    parent = " ".join(label.get("use_in_specific_populations", []))
    m = re.search(r"8\.2 Lactation\b(.*?)(?=8\.[34] (?:Females|Pediatric)|$)", parent, re.S)
    return {**label, "lactation": [m[0]]} if m else label


def to_chunks(rec):
    label, fda = add_lactation(rec["label"]), rec["label"]["openfda"]
    base = {
        "drug": rec["drug"], "aliases": rec["aliases"],
        "product": fda.get("brand_name", [rec["drug"]])[0],
        "manufacturer": fda.get("manufacturer_name", [""])[0],
        "route": ", ".join(fda.get("route", [])).lower(),
        "label_date": "-".join(re.match(r"(\d{4})(\d\d)(\d\d)", label["effective_time"]).groups()),
        "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=" + label["set_id"],
    }
    return [{**base, "section": title, "text": part}
            for key, title in SECTIONS.items()
            for part in split_text(" ".join(label.get(key, [])))]


def main(names):
    path = DATA / "chunks.jsonl"
    old = []
    if names and path.exists():
        old = [json.loads(line) for line in path.open()]
    with ThreadPoolExecutor(8) as pool:
        wanted = names or DRUGS
        recs = list(pool.map(fetch, wanted))
    for name, rec in zip(wanted, recs):
        if rec is None:
            print(f"no single-ingredient prescription label found: {name}")
    recs = [r for r in recs if r]
    fresh = {r["drug"]: to_chunks(r) for r in recs}
    chunks = [c for c in old if c["drug"] not in fresh]
    for new in fresh.values():
        chunks += new
    if not fresh:
        sys.exit("nothing to index")

    from .retrieve import embed, embed_text
    import numpy as np
    vectors = embed([embed_text(c) for c in chunks])
    DATA.mkdir(exist_ok=True)
    with path.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(DATA / "vectors.npy", vectors.astype("float16"))
    print(f"{len({c['drug'] for c in chunks})} drugs, {len(chunks)} chunks")


if __name__ == "__main__":
    main(sys.argv[1:])
