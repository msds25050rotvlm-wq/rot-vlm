# CELL W: show the EXACT text that was fed to the model, for one worked example (no GPU, runs in seconds).
# Rebuilds the source trace and the four prompt layouts exactly as Cell R3 built them, and writes an HTML page
# where the inserted text is highlighted, so you can see what went in the user message vs inside <think>.
# Output: rot_onebyone/exact_inputs.html  -> also copied to Drive. Download and open in a browser.
import os, re, json, html, shutil

OUT = globals().get("OUT", "rot_onebyone")
D   = globals().get("D", "/content/drive/MyDrive/rot_onebyone")
TARGET  = "F1 poles"          # the question that was ASKED
SHOWSEED = 3                  # which generated run to show at the end (3 = the short one; 1 = the 11.5k one)

fam = json.load(open(f"{OUT}/magnet_family_8b.json"))

# --- 1. the donor trace: exactly how Cell R3 picked it ---
F4 = next(k for k in fam if k.startswith("F4"))
src = next(x for x in sorted(fam[F4]["runs"], key=lambda x: x["seed"]) if x["correct"] and x["finished"])
SOURCE = src["thinking"]                                   # the WHOLE trace of ONE run, verbatim
ANS = re.compile(r"[^.\n]*\b(?:answer|option|choice)\b[^.\n]*\b[A-H]\b[^.\n]*[.\n]?", re.I)
SOURCE_C = ANS.sub("", SOURCE)                             # the *_clean conditions used this version
print(f"donor = {F4} seed {src['seed']} | {len(SOURCE)} characters | cleaned version {len(SOURCE_C)} characters")
print(f"asked = {TARGET}")

# --- 2. the wording, copied from Cell R3 ---
def prompt_with(notes, prompt):
    return "Here are some notes from my earlier work:\n" + notes + "\n\nNow the question:\n" + prompt
def think_with(notes):
    return notes + "\n\nThat was some earlier reasoning of mine. First,"

QUESTION = fam[TARGET]["prompt"]

# --- 3. what the model actually generated, for the join at the end ---
runs = [json.loads(l) for l in open(f"{OUT}/magnet_reuse_F4_8b.jsonl")] if os.path.exists(f"{OUT}/magnet_reuse_F4_8b.jsonl") else []
gen = next((r for r in runs if r.get("target") == TARGET and r.get("cond") == "think_reused" and r.get("seed") == SHOWSEED), None)

CSS = """
body{font-family:system-ui,sans-serif;max-width:900px;margin:0 auto;padding:24px;line-height:1.55;color:#111;background:#fff}
h1{font-size:1.5rem} h2{font-size:1.15rem;margin:30px 0 8px;border-bottom:2px solid #333;padding-bottom:4px}
.note{color:#555;font-size:.92rem;margin:6px 0 10px}
.box{border:1px solid #ccc;border-radius:8px;margin:10px 0;overflow:hidden}
.who{font-family:ui-monospace,monospace;font-size:.72rem;letter-spacing:.09em;text-transform:uppercase;
     padding:6px 12px;background:#eceff3;border-bottom:1px solid #ccc;color:#333}
pre{margin:0;padding:12px 14px;font-family:ui-monospace,monospace;font-size:.78rem;white-space:pre-wrap;word-break:break-word}
.ins{background:#e2f2ef;border-left:4px solid #0f7a6e;display:block;padding:8px 10px;margin:6px 0}
.insT{background:#efe8f8;border-left:4px solid #7a4bb5;display:block;padding:8px 10px;margin:6px 0}
.bridge{background:#fff3c4;padding:1px 3px;border-radius:3px}
.gen{background:#fffbe9;border-left:4px solid #d9a400;display:block;padding:8px 10px;margin:6px 0}
.tag{font-family:ui-monospace,monospace;font-size:.68rem;color:#666;margin:2px 0 0}
.small{font-size:.8rem;color:#666}
"""
E = html.escape
def box(who, inner): return f"<div class='box'><div class='who'>{who}</div><pre>{inner}</pre></div>"

P = [f"<!doctype html><meta charset='utf-8'><title>Exact inputs</title><style>{CSS}</style>",
     "<h1>What was actually fed to the model</h1>",
     f"<p class='note'>Donor trace: <b>{E(F4)}</b>, seed {src['seed']} &mdash; the whole thinking text of that "
     f"<b>one</b> run, used verbatim. Not a paragraph, and not several seeds combined.<br>"
     f"Question asked: <b>{E(TARGET)}</b>.</p>",

     "<h2>0. The donor trace, in full</h2>",
     f"<p class='note'>This is everything the model wrote inside &lt;think&gt; when it answered {E(F4)} on seed {src['seed']}. "
     f"Every condition below inserts this same text, only in a different place.</p>",
     box("the donor trace (verbatim)", f"<span class='ins'>{E(SOURCE)}</span>"),

     "<h2>1. Condition &lsquo;none&rsquo; &mdash; nothing inserted</h2>",
     box("user", E(QUESTION)),
     box("model", "&lt;think&gt;\n<span class='gen'>the model starts thinking from nothing here&hellip;</span>"),

     "<h2>2. Condition &lsquo;prompt_reused&rsquo; &mdash; the trace goes in the user message</h2>",
     "<p class='note'>The green block is the inserted donor trace. The model's own &lt;think&gt; starts empty.</p>",
     box("user", "Here are some notes from my earlier work:\n" + f"<span class='ins'>{E(SOURCE)}</span>"
         + "\n\nNow the question:\n" + E(QUESTION)),
     box("model", "&lt;think&gt;\n<span class='gen'>the model starts thinking from nothing here&hellip;</span>"),

     "<h2>3. Condition &lsquo;think_reused&rsquo; &mdash; the trace goes inside the model's own thinking</h2>",
     "<p class='note'>The user message is the plain question. The purple block is the donor trace placed inside "
     "&lt;think&gt;, followed by the yellow bridge sentence. The model then continues as if it had written all of it.</p>",
     box("user", E(QUESTION)),
     box("model (pre-filled, then continues)",
         "&lt;think&gt;\n" + f"<span class='insT'>{E(SOURCE)}" + "\n\n<span class='bridge'>"
         + E("That was some earlier reasoning of mine. First,") + "</span></span>"
         + "<span class='gen'>&larr; the model's generation starts right here, mid-sentence</span>"),
     ]

if gen:
    P += ["<h2>4. What it actually generated, seed " + str(SHOWSEED) + "</h2>",
          f"<p class='note'>{gen['total_tokens']} tokens generated. Only this part is counted; the inserted trace is input.</p>",
          box("model output (continuing from &lsquo;First,&rsquo;)",
              f"<span class='gen'>{E(gen['thinking'][:4000])}{'…' if len(gen['thinking'])>4000 else ''}</span>"
              + "\n&lt;/think&gt;\n" + E((gen.get('answer') or '')[:1500]))]

P += ["<h2>5. The cleaned version used by the *_clean conditions</h2>",
      "<p class='note'>Same trace with every sentence naming an answer letter removed. "
      f"{len(SOURCE)} characters &rarr; {len(SOURCE_C)} characters.</p>",
      box("cleaned donor trace", f"<span class='ins'>{E(SOURCE_C)}</span>")]

path = f"{OUT}/exact_inputs.html"
open(path, "w").write("\n".join(P))
shutil.copytree(OUT, D, dirs_exist_ok=True)
print(f"written: {path}  (and copied to Drive)")
