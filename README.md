# Retrieval of Thought for Vision-Language Models

**Reusing a model's own reasoning across questions about the same image**

MS Data Science thesis (Thesis I), Information Technology University, Lahore.
Student: Imaan Mufti (MSDS25050) · Supervisor: Dr. Ali Murtaza · External supervisor: Dr. Ali Anwar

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
```

## How to run

Requirements: a GPU with at least 24 GB of memory for the 8B model (experiments used an NVIDIA A100 in Google Colab).

```bash
git clone https://github.com/<thesis-account>/rot-vlm.git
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
- **Thesis II (2027):** multi-question visual reasoning dataset, coverage-aware retrieval, a second model family,
  full statistical evaluation.

## Citation of the baseline

Ahmed, A., Khan, A. A., Ahmad, A., Di, S., Liu, Z., Anwar, A. *Retrieval-of-Thought: Efficient Reasoning via Reusing Thoughts.* ICLR 2026. arXiv:2509.21743.
