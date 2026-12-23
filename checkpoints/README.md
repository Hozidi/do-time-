# Trained models

The weights are too large for GitHub.

**Download: [Google Drive — trained checkpoints (~757 MB)](https://drive.google.com/drive/folders/1MDIWUz_PbhHBA4_aSHaYWXCemfeL-XDh?usp=share_link)**

Put the downloaded folders here, so that the paths look like this:

| Folder | What it is | Paper |
|---|---|---|
| `ward/state.pt` | the main WardPFN | Sections 2.4 to 2.6, Table 1 |
| `ward_controls/` | control encoders (independent faults, majority estimate, two more seeds) and the decision models that start from them | Figure 6 |
| `any_source_can_shift/` | eight models: six trained on shared faults, one on independent faults, one on the present round only | Figure 2, the harder pair, the hidden-state swaps, the four schedules |
| `two_clocks/` | the small WardPFN and the Qwen2.5-14B adapter, with their saved answers | Section 2.7, Table 6 |
| `appendix_E/` | the larger ward models | Appendix E |
| `kidney/` | the kidney models, three seeds | Appendix C |

Two models of Table 1 (Single and Clean) are not in the download. Their error counts are in [`table1_midpoint_scores.log`](../paper/2.4-2.5_clock_failures/table1_midpoint_scores.log).
