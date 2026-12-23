# Offline verification

The attached runs are complete. No launch or download is needed. Work in a copy of the extracted Final_Modal folder. Verify the archive contents before regenerating any tables.

```sh
shasum -a 256 -c SHA256SUMS
shasum -a 256 -c SOURCE.sha256
python check_results.py results
python replay.py results
python posthoc.py results/ward/job results/qwen/job
python tabulate.py results
python figure.py
```

The scoring and external analysis use Python 3.11 and NumPy. Checkpoint replay also requires PyTorch. The optional figure uses Matplotlib. Leave assertions enabled. Local verification ran with NumPy 1.24.3 and PyTorch 2.12.0. The original GPU environment is pinned in launch.py. Replaying the final adapter and head uses the stored prompt activations, so a new copy of the 14B base weights is unnecessary.

- PLAN.sha256 and SOURCE.sha256 cover the plan and training and scoring code fixed before the trial. SHA256SUMS covers the full assembled evidence package excluding itself.
- Each agent folder contains the controls, outcome and training evidence. The job subfolder contains train.pt, fit.json, gate.json, raw results, joint predictions and the two switch readouts in answers.npz. The 36 display pairs are ordered by X then Y. The binary label axis is no followed by yes. The final question asks about morning.
- check_results.py uses a second implementation of the true probabilities and switch bisection. replay.py loads the saved weights on CPU. tabulate.py also regenerates the sampled counts, switch estimates, regression risks and external conditional-table calculation.
- posthoc.py is a separate analysis adapted from the earlier 1.5B study. It reads familiar predictions to estimate the local maps. It checks that both primary stages finished before scoring. Simulator parameters only enter the comparison with truth. Its results are saved separately in posthoc.json.
- The six time intervals in questions.csv are half-open. Error rates marked pct are percentages. Differences marked pp are percentage points. Tiny numerical differences in regenerated files can depend on the arithmetic libraries.
