# SETUP (run once): the four-wire question, a model-agnostic run function, and the fixed note texts.
import os, re, ast, json, time, shutil, statistics, torch
from datasets import load_dataset

OUT = "rot_onebyone"; D = "/content/drive/MyDrive/rot_onebyone"      # mount Drive first
os.makedirs(OUT + "/images", exist_ok=True)

# the four-wire question (MMMU Physics validation, first Medium/Hard single-image multiple-choice item)
WIRE_IMG = f"{OUT}/images/wire.png"
for row in load_dataset("MMMU/MMMU", "Physics", split="validation"):
    if (row["question_type"] != "multiple-choice" or row["image_1"] is None
            or row["image_2"] is not None or row["topic_difficulty"] not in {"Hard", "Medium"}):
        continue
    row["image_1"].convert("RGB").save(WIRE_IMG)
    q = row["question"].replace("<image 1>", "the image").removeprefix("the image").removesuffix("the image").strip()
    opts = ast.literal_eval(row["options"])
    WIRE_PROMPT = q + "\n" + "\n".join(f"{'ABCDEFGHIJ'[j]}. {x}" for j, x in enumerate(opts))
    WIRE_PROMPT += "\nThink step by step, then give the letter of the correct answer."
    WIRE_GOLD = row["answer"]
    break
assert WIRE_PROMPT.startswith("For the four identical current-carrying wires") and WIRE_GOLD == "A", "wrong question: tell Claude what it printed"
print("question OK | gold", WIRE_GOLD)

# the same note text that was used in the earlier 4B "both" test (layout + physics rule), word for word
NOTE_LAYOUT = ("Figure description: each circle with a dot is the cross-section of one long straight wire "
               "whose current comes out of the page. The four wires sit at the top, left, right and bottom, "
               "like the corners of a diamond. The right one is P; P and the left wire are at the same height.")
NOTE_RULE = "Reminder: two parallel wires carrying current in the same direction attract each other."
NOTE_BOTH = NOTE_LAYOUT + "\n" + NOTE_RULE

def run_gen(model_, proc_, prompt, image_path, seed, max_new):
    """One run on any model: returns total/thinking tokens, waits, whether it finished, and the text."""
    torch.manual_seed(seed)
    msgs = [{"role": "user", "content": [{"type": "image", "path": image_path}, {"type": "text", "text": prompt}]}]
    inputs = proc_.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to(model_.device)
    t0 = time.time()
    with torch.no_grad():
        out = model_.generate(**inputs, max_new_tokens=max_new, do_sample=True)
    gen = out[0][inputs["input_ids"].shape[-1]:]
    dec = proc_.decode(gen, skip_special_tokens=False)
    for tok in ["<|im_end|>", "<|endoftext|>"]:
        dec = dec.replace(tok, "")
    dec = dec.replace("<think>", "").strip()
    thinking, answer = dec.split("</think>", 1) if "</think>" in dec else (dec, "")
    n_think = len(proc_.tokenizer(thinking, add_special_tokens=False)["input_ids"])
    m = re.findall(r"\b([A-J])\b", answer)
    return {"total_tokens": int(gen.shape[0]), "think_tokens": n_think, "finished": bool(gen.shape[0] < max_new),
            "seconds": round(time.time() - t0, 1), "thinking": thinking.strip(), "answer": answer.strip(),
            "waits": len(re.findall(r"\bWait\b", dec)), "correct": bool(m) and m[-1] == WIRE_GOLD}
