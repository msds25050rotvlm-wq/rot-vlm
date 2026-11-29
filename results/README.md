# Results

Run logs are written by the scripts in `bin/` to `rot_onebyone/` (and copied to Google Drive). Copy them here to
version them with the code. One JSON object per line, per run.

| File | Written by | Contents |
|---|---|---|
| `magnet_family_8b.json` | 01 | baseline runs of the ten magnet questions F0–F9 |
| `magnet_reuse_8b.jsonl`, `magnet_reuse_F4_8b.jsonl`, ... | 03–05, 08–13 | single-image reuse runs (memory, placement, seed) |
| `multi_setup_8b.json` | 14 | the seven images: prompts, gold answers, warm-up questions and donor traces |
| `multi_8b.jsonl` | 14–17 | multi-image runs: none, short notes, full traces, RoT, RoT+TI, all-traces ablation |

Main fields: `cond`, `seed`, `target` or `img`, `memory`, `memory_tokens` (added input), `total_tokens` (generated),
`finished`, `answer`, `thinking`, `correct` (strict parser, finished runs only).
