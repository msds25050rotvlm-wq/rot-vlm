# Experiments: which script produced which result

Section and table numbers refer to `Thesis_I_Proposal_Imaan_Mufti.pdf`. Model: Qwen3-VL-8B-Thinking unless noted.
Seeds are fixed; cap 12,288 generated tokens; a run counts as correct only if it finished and the strict parser
(`src/scoring.py`) reads the gold letter.

| Script | Question it answers | Result in the thesis |
|---|---|---|
| `01_magnet_question_family.py` | Ten questions (F0–F9) about the magnet image, no memory | Table 2, Section 8.1 |
| `02_overlap_map.py` | Which reasoning steps does each run write out? | 5-step chain in ~90% of 33 runs (8.1) |
| `03_extra_baselines.py` | More no-memory runs of the original question | baselines for 8.2 |
| `04_reuse_raw_trace_F4.py` | Raw F4 trace reused on F1 and F7, prompt vs `<think>`; unrelated control | Fig. 3, Table 3 |
| `05_reuse_raw_trace_F6.py` | Raw F6 trace (covers the force step) reused on F7 | coverage result, 8.2 |
| `06_smaller_models.py` | Same study on Qwen3-VL-4B-Thinking | Section 8.6 |
| `07_model_written_template.py` | RoT+TI with a template the model writes from its own trace | Fig. 3 |
| `08_findings_memory.py` | Extracted findings (verbatim sentences) in prompt / `<think>` | Fig. 3, Table 3 |
| `09_bridge_sentence.py` | Does a "this question is different" bridge rescue `<think>`? | Fig. 3, Table 3 |
| `10_think_failure_diagnostics.py` | Why do `<think>` runs fail? (no GPU) | 8.2, "think placement is unreliable" |
| `11_findings_memory_v2.py` | Composition vs retrieval memories for F7 | Fig. 3 |
| `12_graph_ordered_memory.py` | Order learned from first mentions | 8.3 |
| `13_because_edge_graph.py` | Graph with explanatory edges, backward traversal | 8.3, Table 3 |
| `14_multi_image.py` | Short notes and full traces on 7 MMMU Physics images | Table 4, Fig. 4 |
| `15_retrieval_of_thought.py` | RoT and RoT+TI, adapted (A–D) | Tables 4 and 5, Section 8.5 |
| `16_rot_dedup_check.py` | What does embedding de-duplication delete? | Table 5 |
| `17_rot_all_traces.py` | Orbit image: RoT with all three traces | Table 6 |
| `18_strict_rescoring.py` | Re-score all saved runs strictly | Section 7.4 (no accuracy changed) |
| `19`–`21` | Viewers (no GPU) | figures and inspection only |

`bin/archive/` holds earlier exploration (four-wire and gas images, first versions of later scripts). It is kept for
completeness and is not used for any reported number.
