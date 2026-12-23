# Retrieval of Thought for Vision-Language Models

**Reusing a thinking VLM's own reasoning: first on maths and physics images, now on medical images**

MS Data Science thesis (Thesis I), Information Technology University, Lahore.
Student: Imaan Mufti (MSDS25050) · Supervisors: Dr. Ali Murtaza (ITU), Dr. Ali Anwar (external)

---

## The idea in one paragraph

Thinking VLMs such as Qwen3-VL-8B-Thinking write thousands of reasoning tokens for every question. When several
questions are asked about the **same image**, most of that reasoning repeats: reading the figure, recalling the same
law, deriving the same intermediate facts. This project stores the model's **own verbatim reasoning** from earlier
questions about an image as a memory, retrieves the relevant part for a new question, and gives it back to the model,
either in the prompt or inside its `<think>` block. Nothing in the memory is written by another model or by hand. It is
selected from the model's own traces. The main baseline is Retrieval-of-Thought (RoT, Ahmed et al., ICLR 2026),
which is implemented here and adapted to images.

## Main findings so far (Qwen3-VL-8B-Thinking)

| Finding | Evidence |
|---|---|
| Questions about one image share most of their reasoning | the same 5-step chain appears in ~90% of 33 baseline runs over 10 questions |
| Memory in the **prompt** recovers accuracy | hardest question F7: 2/6 → 5–6/6 with every memory format |
| Memory inside **`<think>`** is unreliable | 1–4/6 on F7, even with a bridge sentence and even when the memory states the answer |
| The saving depends on **coverage** | a trace covering the force step: 1,861 generated tokens, 6/6, vs. 4,320 tokens and 3/6 without it |
| Short notes generalise across images | 7 MMMU Physics images: 28/28 correct (no memory: 24/28), lower cost on 4/7 |
| RoT as published underperforms on own-reasoning memory | 22–23/28; embeddings treat "left" and "right" as the same step (fixed with a grounding check) |

Full results, tables and analysis: [`docs/Thesis_I_Proposal_Imaan_Mufti.pdf`](docs/Thesis_I_Proposal_Imaan_Mufti.pdf).

## Medical images (Thesis II exploration, Dec 2026)

The idea was moved to radiology, where many questions are asked about the same scans. Model: Qwen3-VL-4B-Thinking on
Kaggle T4. Details, cells and run files: [`medical/README.md`](medical/README.md).

| Finding | Evidence |
|---|---|
| Simple medical VQA leaves nothing to save | VQA-RAD: 100–700 thinking tokens per question |
| Reuse needs visible evidence | Pancreas case: 0/3 in every condition, even with the expert's findings as memory |
| Own memory fixes a model that is always wrong | Kidney case: no memory 0/6 → own thinking 4/6, expert findings 4/6, RoT graph (Walk F, automatic) 4/6 |
| Complete memory is cheap, partial memory is not | Right answers with expert findings used as few as 424 tokens; the incomplete graph memory raised the median to 3,057 |
| Where the thinking goes | Loops/re-checking ~21%, textbook rules ~17%, left/right orientation <1% (15 traces, 6 patients) |

**Current direction:** memory for the same image is effectively a multi-turn conversation, so the goal is now memory
that transfers to a **new patient in a new session**, built from steps the model redoes from scratch every time
(textbook rules, loops).

## Repository layout

```
src/        core methods (importable)
  rot.py        Retrieval-of-Thought: templates, thought graph, traversal, the paper's prompts, grounding check
  scoring.py    strict answer parsing used for every reported number
lib/        shared utilities
  vlm.py        model loading and gen_img(): one seeded run, optional <think> prefill, token counting
  data.py       loading MMMU items as (image, prompt, gold)
bin/        experiment scripts, numbered in the order they were run (each one is a resumable Colab cell)
  00_setup.py                    run first: Drive, model, shared names
  01–07                          single-image study: question family, overlap, raw-trace reuse, smaller models
  08–13                          memory formats: findings, bridge, diagnostics, graph-ordered and because-edge graphs
  14                             multi-image study (7 MMMU Physics images)
  15–17                          Retrieval-of-Thought baseline, de-duplication check, all-traces ablation
  18                             strict re-scoring audit of every saved run
  19–21                          viewers: example images, trace viewer, inserted-text viewer
  archive/                       earlier exploratory runs (four-wire and gas images, superseded versions)
docs/       thesis document (PDF) and its LaTeX source; EXPERIMENTS.md maps scripts to results
tests/      unit tests for the RoT implementation (CPU, no model needed)
results/    run logs (JSONL) copied from Drive
notebooks/  Colab notebook that runs the scripts
medical/    medical-image experiments (Dec 2026): Kaggle cells, run files, analysis; see medical/README.md
  cells/        med1–med19d, in the order they were run
  results/      kidney, pancreas and screening runs (JSONL) + summary CSVs
  analysis/     token_share.py: where the thinking goes, by sentence type
```

## How to run

Requirements: a GPU with at least 24 GB of memory for the 8B model (experiments used an NVIDIA A100 in Google Colab).

```bash
git clone https://github.com/msds25050rotvlm-wq/rot-vlm.git
cd rot-vlm
pip install -r requirements.txt
python tests/test_rot.py          # 16/16 checks, CPU only
```

In Colab (see `notebooks/run_in_colab.ipynb`):

```python
%cd rot-vlm
%run -i bin/00_setup.py                    # mounts Drive, loads Qwen3-VL-8B-Thinking
%run -i bin/14_multi_image.py              # e.g. the multi-image study
%run -i bin/15_retrieval_of_thought.py     # RoT (set RUN_GPU = True inside to generate)
```

Every script appends one JSON line per run to `rot_onebyone/` and copies it to Drive, so rerunning after a
disconnect skips finished runs. Seeds are fixed (`torch.manual_seed`); the generation cap is 12,288 tokens.

## Status

- **Thesis I (Dec 2026):** proof of concept complete: single-image study, five memory formats, two placements,
  generalisation to seven images, RoT baseline with tests, scoring audit.
- **Medical exploration (Dec 2026):** screening of VQA-RAD, Step-CoT and MedThinkVQA; warm-up and memory tests on
  two patients (pancreas, kidney); RoT graph with Walk F; analysis of where the thinking goes.
- **Next:** literature review; screen 20–30 more MedThinkVQA patients; memory that transfers across patients (one step
  vs multi-step, prompt vs `<think>`); a second model family and full statistical evaluation.

## Data

Medical cases are from MedThinkVQA (`bio-nlp-umass/MedThinkVQA`, Eurorad teaching cases), CC BY-NC-SA 4.0,
research and education only. No images are stored in this repository.

## Citation of the baseline

Ahmed, A., Khan, A. A., Ahmad, A., Di, S., Liu, Z., Anwar, A. *Retrieval-of-Thought: Efficient Reasoning via Reusing Thoughts.* ICLR 2026. arXiv:2509.21743.
