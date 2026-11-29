import re
OPTS = {"A": ("right", "right"), "B": ("right", "left"), "C": ("left", "right"), "D": ("zero", "left")}

def clean(t):
    return re.sub(r"[*_#`$\\{}]", "", t)

def find_dir(text, anchor, window=160):
    """direction stated right after the LAST mention of `anchor` (the final summary usually comes last)"""
    hits = list(re.finditer(anchor, text, re.I))
    for h in reversed(hits):
        seg = text[h.end():h.end() + window]
        m = re.search(r"\b(right|left)\b|\b(zero|no force|no direction)\b", seg, re.I)
        if m:
            return "zero" if m.group(2) else m.group(1).lower()
    return None

def parts(answer):
    t = clean(answer)
    force = find_dir(t, r"force on the magnet")
    field = find_dir(t, r"(magnetic )?field at the cent(er|re)( of the loop)?|induced (magnetic )?field")
    m = re.findall(r"\b([A-D])\b", t)
    letter = m[-1] if m else None
    consistent = None
    if letter and force and field:
        consistent = OPTS[letter] == (force, field)
    return force, field, letter, consistent
