"""Amendment 9 (21 Dec 2026): evaluate each five-minute slot at its midpoint.

Time is continuous in the simulator; inference runs on 288 slots of 5 minutes. The original grid evaluated each slot
at its start (t = g / 12) and counted both ends of a dose window, so under the prior a dose window held 35.79% of
the mass instead of 34.375%. At slot midpoints (t = (g + 0.5) / 12) every window edge and every prior edge falls on a
slot boundary, and the prior mass in a window is exact (34.375%). Slot g is still the drawn time's floor(12 T).

apply() switches every module constant computed from the grid; call it right after set_world, before any posterior.
"""
import numpy as np


def apply(midpoints: bool = True):
    from .. import time_of_day_world as w
    from . import mix_eval as E
    from .. import time_of_day_pfn as P
    w.GRID = (np.arange(288) + (0.5 if midpoints else 0.0)) / 12.0
    w._TG = w.GRID[None, :, None] - w.LAG[None, None]
    w.P_IN = float((w.prior_density() * w.in_window(w.GRID)).sum())
    E.WIN = w.in_window(w.GRID).astype(float)
    P.IN_WIN = w.in_window(w.GRID).astype(np.float32)
    return float((w.prior_density() * w.in_window(w.GRID)).sum() / w.prior_density().sum())
