# Where does the thinking go? Splits every NO-MEMORY diagnosis trace (6 MedThinkVQA patients, 15 traces) into sentences,
# labels each by keyword rules (loop/re-check, orientation, textbook rule, option elimination, history, seeing the image, other),
# and prints each type's share of the thinking text. CPU only. Labels are rough: the first matching rule wins.
# Usage: python analysis/token_share.py [results_folder]
import json, re, collections, statistics as st
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
M = os.path.join(RES, "screening"); K = RES
traces=[]
for r in map(json.loads,open(f"{M}/screen_medthink_4b.jsonl")):
    if r.get("pred") is not None: traces.append((r["case"],"15dec",r["right"],r["thinking"]))
for r in map(json.loads,open(f"{K}/kidney/baseline_qwen4b.jsonl")):
    traces.append(("case10225",f"s{r['seed']}",r["right"],r["thinking"]))
for r in map(json.loads,open(f"{K}/pancreas/memory_test_qwen4b.jsonl")):
    if r["cond"]=="none": traces.append(("case10728",f"s{r['seed']}",r["pred"]=="E",r["thinking"]))
CATS=[
 ("loop / re-check", r"^\s*(?:wait|but wait|hmm|actually|alternatively|on second thought|let me (?:re-?)?(?:check|look|think|re-?examine|reconsider|go back|confirm|verify)|let's (?:re-?)?(?:check|look again|re-?examine|reconsider|go back)|going back|again,|re-?examin|reconsider)|\b(?:let me check again|look again|re-?check|double-check|re-?read)\b"),
 ("orientation (left/right)", r"(?:left|right) side of the image|patient'?s (?:left|right)|radiolog\w* convention|image'?s (?:left|right)|(?:left|right) of the image|flipped|mirror"),
 ("textbook rule", r"\b(?:typically|usually|often|commonly|classic(?:ally)?|characteristic|is a (?:type|form|condition|common)|presents? with|caused by|risk factor|are known|tends? to|can cause|can present|associated with)\b"),
 ("option elimination", r"\b(?:option|options)\b|\([A-E]\)|^\s*[A-E][.):]|\b(?:rule[sd]? out|unlikely|less likely|more likely|most likely|doesn'?t fit|does not fit|fits|consistent with|inconsistent)\b"),
 ("history", r"\b(?:patient|history|fever|febrile|pain|year-old|laborator|haemoglobin|hemoglobin|symptom|admitted|clinical)\b"),
 ("seeing the image", r"\bimage \d|\bimages?\b|\b(?:shows?|showing|seen|visible|appears?|lesion|mass|hypo\w*|hyper\w*|enhanc\w*|contrast|ct|mri|ultrasound|kidney|liver|pancrea\w*)\b"),
]
def label(s):
    for name,p in CATS:
        if re.search(p,s,re.I): return name
    return "other / self-talk"
split=lambda t:[s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+",t) if s.strip()]
rows=[]; ex=collections.defaultdict(list); allc=collections.Counter()
for case,run,right,th in traces:
    c=collections.Counter()
    for s in split(th):
        lab=label(s); c[lab]+=len(s); allc[lab]+=len(s)
        if len(ex[(lab,case)])<3 and 25<len(s)<220: ex[(lab,case)].append(s)
    tot=sum(c.values()); rows.append((case,run,right,len(th.split()),{k:100*v/tot for k,v in c.items()}))
names=[n for n,_ in CATS]+["other / self-talk"]
print("case       run    right words | "+" | ".join(n[:10] for n in names))
for case,run,right,w,p in rows:
    print(f"{case} {run:6} {str(right):5} {w:5} | "+" | ".join(f"{p.get(n,0):10.0f}" for n in names))
T=sum(allc.values()); print("\nALL TRACES (% of thinking text):"); [print(f"  {n:26s} {100*allc[n]/T:5.1f}%") for n in names]
json.dump({"all": {n: 100*allc[n]/T for n in names}}, open(os.path.join(RES, "token_share.json"), "w"), indent=1)
print("\nEXAMPLES")
for n in ["loop / re-check","orientation (left/right)","textbook rule","option elimination"]:
    print("\n##",n)
    for case in ["case10225","case10728","case10025","case10367","case10443","case10550"]:
        for s in ex.get((n,case),[])[:2]: print(f"  [{case}] {s}")
