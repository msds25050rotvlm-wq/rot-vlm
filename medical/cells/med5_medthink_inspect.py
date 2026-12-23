# MED STEP 5a: LOOK at MedThinkVQA before screening (no GPU work, ~1 minute).
# I could not read the dataset page from here, so this cell prints the real field names and one example case.
# Paste the whole output back; then I write the screening cell to match the real fields exactly.
# Streaming = it only downloads the first couple of cases, not the whole dataset.
from datasets import load_dataset
from PIL import Image

REPO = "bio-nlp-umass/MedThinkVQA"
try:
    ds = load_dataset(REPO, split="test", streaming=True)
except Exception as e:
    print("default config failed:", repr(e)[:300])
    from datasets import get_dataset_config_names
    print("configs:", get_dataset_config_names(REPO))
    raise

def show(v, depth=0):
    pad = "    " * depth
    if isinstance(v, Image.Image):
        return f"<image {v.size} {v.mode}>"
    if isinstance(v, dict):
        return "{\n" + "\n".join(f"{pad}    {k}: {show(x, depth + 1)}" for k, x in v.items()) + f"\n{pad}}}"
    if isinstance(v, list):
        if not v:
            return "[]"
        return f"list of {len(v)}: [" + ", ".join(show(x, depth + 1) for x in v[:3]) + (" ..." if len(v) > 3 else "") + "]"
    s = str(v).replace("\n", " ")
    return repr(s[:300] + (" …" if len(s) > 300 else ""))

for i, row in enumerate(ds):
    print(f"\n================ CASE {i} ================")
    for k, v in row.items():
        print(f"{k}: {show(v)}")
    if i == 1:
        break
