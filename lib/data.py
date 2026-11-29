"""MMMU items used in the thesis: load one validation item as (image path, multiple-choice prompt, gold letter)."""
import ast
import os

TAIL = "Think step by step, then give the letter of the correct answer."
LETTERS = "ABCDEFGHIJ"
MAGNET_ID = "validation_Physics_2"      # the single-image study (bar magnet + loop pulled to the right)


def load_mmmu_item(item_id, out_dir, subject="Physics", split="validation"):
    """Save the item's image to out_dir/images/<id>.png and return (img_path, prompt, gold)."""
    from datasets import load_dataset
    ds = load_dataset("MMMU/MMMU", subject, split=split)
    ex = next(e for e in ds if e["id"] == item_id)
    os.makedirs(f"{out_dir}/images", exist_ok=True)
    img_path = f"{out_dir}/images/{item_id}.png"
    ex["image_1"].convert("RGB").save(img_path)
    opts = ast.literal_eval(ex["options"])
    q = ex["question"].replace("<image 1>", "the figure").strip()
    prompt = q + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts)) + "\n" + TAIL
    return img_path, prompt, ex["answer"]
