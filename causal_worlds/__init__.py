"""Learning Causal Worlds: SCM simulator, exact Bayes-optimal reference policy and regret gate for LLM agents."""
from .world import World, Exogenous, Linear, Polynomial, Custom, Constant
from .simulator import EnvBatch, CausalWorldSimulator
from .filtering import ShiftFilter
from .rollout import Rollout, gate_table, run_policy, reference_policies, expected_regret, snap_idx, DELTA
from .recovery import recover_cbn, true_effects
from .presets import get_world, lcw_pilot_v2, hvac_notebook, hvac_periodic, PRESETS

__version__ = "0.1.0"
