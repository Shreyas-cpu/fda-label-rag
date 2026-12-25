"""Retrieval check: does a passage containing the answer reach the top results?

Each case is (question, drug, regex the passage must contain). No API key needed.
"""
import re
import time

from fda_rag.retrieve import Index

CASES = [
    ("Can I drink grapefruit juice with simvastatin?", "simvastatin", r"grapefruit"),
    ("Is lisinopril safe during pregnancy?", "lisinopril", r"fetal toxicity|oligohydramnios"),
    ("What is the boxed warning for warfarin?", "warfarin", r"major or fatal bleeding"),
    ("Can metformin cause lactic acidosis?", "metformin", r"lactic acidosis"),
    ("Can I take Lipitor with liver disease?", "atorvastatin", r"liver failure|decompensated cirrhosis|active liver disease"),
    ("Does Zoloft raise suicide risk in young people?", "sertraline", r"suicidal"),
    ("What happens if I stop Xarelto early?", "rivaroxaban", r"premature discontinuation"),
    ("What happens when alprazolam is combined with opioids?", "alprazolam", r"opioids.{0,200}(sedation|respiratory depression)"),
    ("Can ciprofloxacin damage tendons?", "ciprofloxacin", r"tendon rupture"),
    ("Can Viagra be taken with nitrates for chest pain?", "sildenafil", r"nitrate"),
    ("How does omeprazole work?", "omeprazole", r"proton pump|H\+/K\+"),
    ("How does metformin lower blood sugar?", "metformin", r"hepatic glucose production"),
    ("How does apixaban prevent clots?", "apixaban", r"inhibitor of FXa|factor Xa|inhibits free"),
    ("What are signs of lithium poisoning?", "lithium", r"lithium toxicity"),
    ("Does lamotrigine cause a skin rash?", "lamotrigine", r"serious skin rash|Stevens-Johnson"),
    ("Can isotretinoin cause birth defects?", "isotretinoin", r"birth defects"),
    ("Is there a thyroid cancer risk with Ozempic?", "semaglutide", r"thyroid C-cell"),
    ("Can levothyroxine be used for weight loss?", "levothyroxine", r"obesity"),
    ("Can someone with a seizure disorder take bupropion?", "bupropion", r"seizure disorder"),
    ("How long does fluoxetine stay in the body?", "fluoxetine", r"half-life"),
    ("What if someone overdoses on oxycodone?", "oxycodone", r"naloxone|opioid antagonist"),
    ("Can ibuprofen cause stomach bleeding?", "ibuprofen", r"gastrointestinal.{0,80}bleeding"),
    ("Is celecoxib okay after heart bypass surgery?", "celecoxib", r"CABG|coronary artery bypass"),
    ("Does quetiapine increase death in elderly dementia patients?", "quetiapine", r"dementia-related psychosis"),
    ("Can amiodarone harm the lungs?", "amiodarone", r"pulmonary toxicity"),
    ("What does digoxin interact with?", "digoxin", r"P-gp|P-glycoprotein|quinidine"),
    ("Can Jardiance cause ketoacidosis?", "empagliflozin", r"ketoacidosis"),
    ("Can Januvia cause pancreatitis?", "sitagliptin", r"pancreatitis"),
    ("Does Plavix work in poor metabolizers?", "clopidogrel", r"poor metabolizers"),
    ("Can montelukast cause mood changes?", "montelukast", r"neuropsychiatric"),
    ("Should amoxicillin be avoided with penicillin allergy?", "amoxicillin", r"hypersensitivity|anaphyla"),
    ("Can azithromycin affect heart rhythm?", "azithromycin", r"QT"),
    ("Does spironolactone raise potassium?", "spironolactone", r"hyperkalemia"),
    ("Can stopping metoprolol suddenly be dangerous?", "metoprolol", r"abrupt"),
    ("Can people with asthma take carvedilol?", "carvedilol", r"asthma|bronchospas"),
    ("What is losartan used for?", "losartan", r"indicated for|indicated to"),
    ("How often is methotrexate taken for rheumatoid arthritis?", "methotrexate", r"once weekly"),
    ("Does tramadol affect breathing in children?", "tramadol", r"respiratory depression.{0,250}children|children.{0,250}respiratory depression"),
    ("Does gabapentin make people sleepy?", "gabapentin", r"somnolence"),
    ("Does prednisone weaken bones?", "prednisone", r"osteoporosis|bone"),
]

# Written after tuning on CASES and never tuned on.
HELD_OUT = [
    ("Can I drink alcohol while on metformin?", "metformin", r"alcohol"),
    ("Is Crestor safe while breastfeeding?", "rosuvastatin", r"breast"),
    ("Does amlodipine cause swollen ankles?", "amlodipine", r"edema"),
    ("Can hydrochlorothiazide trigger gout?", "hydrochlorothiazide", r"gout|hyperuricemia"),
    ("Can Lasix cause hearing loss?", "furosemide", r"hearing|ototoxic"),
    ("Can glipizide make blood sugar too low?", "glipizide", r"hypoglycemia"),
    ("Can I take escitalopram with an MAOI?", "escitalopram", r"MAOI"),
    ("Do antibiotics like Cipro interact with tizanidine?", "ciprofloxacin", r"tizanidine"),
    ("Can Eliquis be used with mechanical heart valves?", "apixaban", r"prosthetic heart valve"),
    ("What should I do if I miss a dose of Xarelto?", "rivaroxaban", r"missed dose|dose is (missed|not taken)|miss"),
    ("What foods affect warfarin?", "warfarin", r"vitamin K"),
    ("Can Seroquel cause weight gain?", "quetiapine", r"weight gain"),
    ("Does Prozac affect bleeding risk?", "fluoxetine", r"bleeding"),
    ("Can omeprazole lower magnesium?", "omeprazole", r"hypomagnesemia"),
    ("Can Viagra cause vision loss?", "sildenafil", r"NAION|loss of vision|vision loss"),
    ("Who should not take methotrexate?", "methotrexate", r"contraindicated"),
    ("Can gabapentin be stopped suddenly?", "gabapentin", r"abrupt|withdraw|gradual"),
    ("How should Ozempic be stored?", "semaglutide", r"refrigerat|36"),
    ("Does Synthroid interact with calcium supplements?", "levothyroxine", r"calcium carbonate|calcium"),
    ("Can celecoxib raise the chance of a heart attack?", "celecoxib", r"myocardial infarction"),
]


def main():
    ix = Index.load()
    ix.search("warm up")
    out = {}
    for name, cases in (("Development", CASES), ("Held-out", HELD_OUT)):
        print(f"\n{name}")
        out[name] = run(ix, cases)
    return out


def run(ix, CASES):
    ok = lambda c, drug, pat: c["drug"] == drug and re.search(pat, c["text"], re.I)
    missing = [q for q, d, p in CASES if not any(ok(c, d, p) for c in ix.chunks)]
    assert not missing, f"no passage in the data can satisfy: {missing}"
    print(f"{len(CASES)} questions, {len(ix.chunks)} passages\n")
    print("| Search | Hit@1 | Hit@3 | Hit@6 | MRR | ms/query |\n|---|---|---|---|---|---|")
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        start, ranks, misses = time.perf_counter(), [], []
        for q, drug, pat in CASES:
            hits = [i for i, c in enumerate(ix.search(q, 6, mode), 1) if ok(c, drug, pat)]
            ranks.append(hits[0] if hits else 99)
            if not hits:
                misses.append(q)
        ms = (time.perf_counter() - start) * 1000 / len(CASES)
        hit = lambda k: sum(r <= k for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r < 99) / len(ranks)
        print(f"| {mode} | {hit(1):.0%} | {hit(3):.0%} | {hit(6):.0%} | {mrr:.2f} | {ms:.1f} |")
        results[mode] = {"hit6": hit(6), "misses": misses}
    print("\nHybrid misses:", results["hybrid"]["misses"] or "none")
    return results


if __name__ == "__main__":
    main()
