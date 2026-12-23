# Interchange interventions on the clock-world agents (fixed 21 December 2026, before any held-out evaluation)

**Question.** Do the trained agents hold the two display mechanisms as separate internal variables? If so, setting each
variable by intervention inside the network should give the correct answer for the four combinations of trained
faults, which both agents get wrong when the combination is written in the prompt.

**Agents.** The frozen `Final_Modal` checkpoints, with no weights changed:
- the clock-world WardPFN (seed 840391);
- Qwen2.5-14B-Instruct with its trained adapter and head (seed 840379), replayed from the cached activations.

**High-level causal model.** The true SCM of the clock world. For question e under shift command (sx, sy), display
X's mechanism depends only on sx and display Y's only on sy. The time T stays latent.

**Intervention sites.**
- WardPFN: the token-0 representation after the final LayerNorm (128 dimensions), which the head reads together with
  the raw question field.
- Qwen: the standardised head input (5,120 dimensions), that is, the normalised final residual stream with the adapter
  added.

**Interventions.** An interchange on subspaces S_X and S_Y with orthonormal bases W_X and W_Y:
h' = h_b + W_X W_X^T (h_x - h_b) + W_Y W_Y^T (h_y - h_b).
Here h_b is the base input's representation, h_x is the representation of the source that sets X, and h_y is the
representation of the source that sets Y.

**Method A, parameter-free arithmetic.**
h = h(e,0,0) + [h(e,sx,0) - h(e,0,0)] + [h(e,0,sy) - h(e,0,0)].
Nothing is fitted.

**Method B, distributed alignment search (Geiger et al.).**
- W = [W_X | W_Y] is orthonormal, of size d x 2k, obtained by QR of a free matrix.
- Primary k = 4; k = 1 and k = 16 are secondary.
- Training minimises cross-entropy to the true joint law, using **familiar targets only**.
  - Single-source interchanges: base and source are drawn from F = {(0,0), (+1,0), (-1,0), (0,+1), (0,-1)}. The
    target for an interchange on S_X is (sx_source, sy_base), and it is kept only if one of the two is zero. The same
    holds for S_Y.
  - Two-source interchanges: S_X from s1, S_Y from s2, on any base in F. The target is (s1_x, s2_y), kept only if
    one of the two is zero.
  - All seven questions are used. Adam, learning rate 0.01, 600 full-batch steps, seed 0.
- The combination targets (+1,+1), (+1,-1), (-1,+1) and (-1,-1) never enter the loss.

**Held-out tests**, for each combination (sx, sy) with both non-zero:
- T1: base (0, sy), with S_X taken from (sx, 0).
- T2: base (sx, 0), with S_Y taken from (0, sy).
- T3: base (0, 0), with S_X taken from (sx, 0) and S_Y from (0, sy).

**Criterion** (the same as `Final_Modal`): a combination passes if all seven questions have error within 3 points of
the Bayes error under the true law.

**Controls.**
- No patch: the base output.
- The agent's own answer to the combined prompt, from `pairs.json`. It already fails all four.
- 20 random orthonormal subspaces of the same size, untrained, for T1 to T3.
- Fit on the familiar interchanges. If DAS cannot fit them, its held-out results are not interpreted.
- The naive controls in `pairs.json` (ignore the faults, drop the affected display, integer shift, best single fault)
  all fail by 8 points or more, so a pass cannot come from ignoring one fault.

**What a pass would show.** The network contains variables for the two display mechanisms that compose correctly when
set by intervention. Its behavioural failure would then lie in how a combined prompt is encoded, not in what the head
knows.

**What it would not show.**
- An internal time variable.
- Anything about new fault sizes, which are not tested.
- That the network uses these subspaces when it answers a prompt. Subspace patching can activate dormant pathways
  (Makelov et al., 2024), and Method A is less exposed to this than DAS.

**Reporting.** Everything is reported: both agents, all k, all controls and all failures.
