# SETUP: run this first in every Colab session, with  %run -i bin/00_setup.py  (the -i keeps the variables).
# It mounts Drive, restores saved results, loads the model and defines the names every other script uses:
#   OUT, D, gen_img, tk, score, model8, processor8, MAGNET_IMG, MAGNET_PROMPT, MAGNET_GOLD
# All results are appended to OUT/*.jsonl|json and copied to Drive (D) after every run, so every script is resumable.
import os, sys, json, shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, REPO)
MODEL_NAME = os.environ.get("ROT_MODEL", "Qwen/Qwen3-VL-8B-Thinking")   # or Qwen/Qwen3-VL-4B-Thinking

OUT = "rot_onebyone"                                   # local working folder
D = "/content/drive/MyDrive/rot_onebyone"              # Drive copy (results survive a disconnect)
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    D = os.path.join(REPO, "results", "drive_copy")     # outside Colab: keep a copy inside the repo
os.makedirs(OUT, exist_ok=True)
if os.path.exists(D):
    shutil.copytree(D, OUT, dirs_exist_ok=True)
    print("restored from", D, ":", len(os.listdir(OUT)), "files")

from lib import vlm
from lib.data import load_mmmu_item, MAGNET_ID
from src.scoring import score

model8, processor8 = vlm.load_model(MODEL_NAME)
gen_img, tk = vlm.gen_img, vlm.tk

MAGNET_IMG, MAGNET_PROMPT, MAGNET_GOLD = load_mmmu_item(MAGNET_ID, OUT)
fam = f"{OUT}/magnet_family_8b.json"                   # reuse the exact prompt the saved runs used, if present
if os.path.exists(fam):
    MAGNET_PROMPT = json.load(open(fam)).get("F0 full question", {}).get("prompt", MAGNET_PROMPT)
print("magnet item:", MAGNET_ID, "| gold", MAGNET_GOLD)
