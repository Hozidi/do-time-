"""
Prints the paper's main numbers from the saved results, section by section, and stops if one does not match.
Plain Python: nothing to install, no model weights, about a second.

    python check_numbers.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

PAPER = Path(__file__).resolve().parent / "paper"
load = lambda p: json.loads((PAPER / p).read_text())
rows = lambda p: list(csv.DictReader((PAPER / p).open(newline="")))


def show(label, got, paper):
    """Print one number and compare it with the paper's."""
    if got != paper:
        raise SystemExit(f"MISMATCH  {label}: saved results give {got}, the paper says {paper}")
    text = " to ".join(map(str, got)) if isinstance(got, tuple) else " / ".join(map(str, got)) if isinstance(got, list) else str(got)
    print(f"   {label:<88}{text}")


def section_24():
    print("\nSection 2.4  Learning across clock failures")
    d = load("2.4-2.5_clock_failures/ward_checks.json")
    for world, name, paper in ((1, "4 rounds over 3 hours", (7.0, 7.7)), (2, "7 rounds over 12 hours", (0.6, 0.8))):
        b = d["lower_bounds"][f"world {world}, minimax over priors"]
        show(f"Table 2, regret nobody can avoid, {name} (points)", (b["lower_bound_points"], b["upper_bound_points"]), paper)


def section_25():
    print("\nSection 2.5  Telling the passage of time from a clock failure")
    d = load("2.4-2.5_clock_failures/ward_checks.json")
    log = (PAPER / "2.4-2.5_clock_failures/table1_midpoint_scores.log").read_text()
    ward = "server +3 h (four clocks wrong)"
    line = next(l for l in log.splitlines() if l.startswith(ward + " ["))
    ward_pfn, _, clean = [json.loads("[" + p.split("]")[0] + "]") for p in line.split("[")[1:]]      # [slot start, slot midpoint]
    show("Table 1, server 3 h fast: WardPFN, dosing errors (%)", d["test_wards"][ward]["WardPFN"]["error"], 2.2)
    show("Table 1, server 3 h fast: model trained without faults (%)", clean[0] / 5, 38.6)
    show("   the same two, scored at interval midpoints (%)", [ward_pfn[1] / 5, clean[1] / 5], [2.4, 38.6])
    show("Error with 1, 5 and 25 records in the ward (%)", [d["ward_size_server_ward"][k]["error"] for k in ("1", "5", "25")], [32.2, 12.0, 2.2])
    show("Error when patients in a ward have different faults (%)", d["mixed_wards"][ward]["mixed ward"], 44.6)
    runs = load("2.4-2.5_clock_failures/any_source_training.json")["runs"]
    shared = [r for k, r in runs.items() if k.startswith(("sources", "breaks from 1 hour"))]
    follow = lambda r, cue: round(100 * r["probes"][cue]["WardPFN"])
    pair = lambda r: r["scenarios"]["WardPFN"]["AB both right (%)"]
    span = lambda v: (min(v), max(v))
    server, light_body = "server (four clocks)", "light and body"
    show("Figure 2, follows four wrong clocks: trained on independent faults (%)", follow(runs["independent faults, seed 0"], server), 96)
    show("Figure 2, follows four wrong clocks: six models trained on shared faults (%)", span([follow(r, server) for r in shared]), (1, 3))
    show("Follows light and physiology together: the same six models (%)", span([follow(r, light_body) for r in shared]), (97, 99))
    show("Harder pair, both decisions right: the six models (%)", span([pair(r) for r in shared]), (62.2, 95.4))
    show("Harder pair: independent faults / present round only / full history (%)",
         [pair(runs[k + ", seed 0"]) for k in ("independent faults", "present round only", "sources")], [7.5, 37.0, 74.3])
    edits = rows("2.5_time_inside_the_model/ward_conflict.csv")
    for method, name, paper in (("time_6", "the donor's six time directions", 89.5), ("matched_norm", "a scrambled edit of the same size", 5.7)):
        g = [r for r in edits if r["method"] == method and r["shift"] == "0"]
        show(f"Hidden-state swap, decision follows the donor: {name} (%)", round(mean(float(r["true_target_action_pct"]) for r in g), 1), paper)


def section_26():
    print("\nSection 2.6  Reusing the representation for new decisions")
    share = defaultdict(list)
    for r in rows("2.6_new_schedules/paired_test_counts.csv"):
        group = r["model"] if r["model"] in ("independent_faults", "present_round_only") else "shared"
        share[group].append(100 * int(r["both_correct_midpoint"]) / int(r["eligible"]))
    for group, name, paper in (("shared", "six models trained on shared faults", (92.1, 99.6)), ("independent_faults", "independent faults", (1.1, 6.4)),
                               ("present_round_only", "present round only", (90.4, 96.3))):
        show(f"Four schedules, both decisions right: {name} (%)", (round(min(share[group]), 1), round(max(share[group]), 1)), paper)
    d = load("2.6_new_schedules/labels_to_success.json")
    for task, paper in (("original doses", 30), ("revised doses", 20), ("meals", 20), ("night shift", 1)):
        show(f"Fewer decision labels after pretraining on time: {task} (times)", round(median(d["from scratch"][task]) / median(d["pretrained on true time"][task])), paper)


def section_27():
    print("\nSection 2.7  Reading the causal network back from decisions (the small clock world)")
    folder = "2.7_network_recovery"
    scores = rows(f"{folder}/scores.csv")
    for agent, name in (("ward", "WardPFN"), ("qwen", "Qwen2.5-14B")):
        gate = load(f"{folder}/results/{agent}/job/gate.json")
        show(f"{name}: arrows read back from its decisions", sorted(gate["readout"]["edges"]), ["T->X", "T->Y"])
        show(f"{name}: largest error in any recovered row (limit 0.035)", round(max(v["max_tv"] for v in gate["readout"]["rows"].values()), 4), 0.0092)
        mine = [r for r in scores if r["agent"] == agent]
        if Counter(r["group"] for r in mine) != {"combination": 4, "new_single": 6, "new_pair": 21}:
            raise SystemExit("MISMATCH  the 31 held-out settings")
        show(f"{name}: held-out settings passed, out of 31", sum(r["direct_pass"] == "True" for r in mine), 0)
        show(f"{name}: the same, once the two rules are supplied", sum(r["external_posthoc_pass"] == "True" for r in mine), 31)


def section_3():
    print("\nSection 3  Timeductor pilot (elapsed time)")
    for method, name in (("trained", "recurrent model"), ("solve", "direct matrix solution")):
        r, = [r for r in rows("3_timeductor/summary.csv") if (r["source"], r["N"], r["method"], r["block"]) == ("Ward", "120000", method, "new_gap")]
        show(f"Longer gaps passed, out of {r['total']}: {name}", int(r["passed"]), 1152)


def appendices():
    print("\nAppendix C  Kidney function")
    g = load("C_kidney/worst_gaps.json")["main_worst_gaps"]
    show("Worst excess error, trained with marker shifts (points)", round(max(g["trained across interventions"]), 1), 2.4)
    show("Worst excess error, trained without them (points)", tuple(round(f(g["trained without clock breaks"]), 1) for f in (min, max)), (5.1, 5.6))
    p = load("C_kidney/ark_test.json")["primary"]
    show("ARK cohort, GFR within 30%: model trained in simulation (%)",
         tuple(round(p[f"synthetic-world Bayes reader, {k} body size"]["p30"]) for k in ("with", "without")), (74, 76))
    show("ARK cohort, GFR within 30%: combined CKD-EPI equation (%)", round(p["CKD-EPI 2021 creatinine + cystatin C"]["p30"]), 70)
    print("\nAppendix E  The ward world (no recovery claimed)")
    for f, kind, paper in ((("drawn_240min", "drawn_H100", "drawn_cpu"), "drawn times", (1.3, 1.5)), (("posterior_4242", "posterior_4243"), "the posterior", (0.4, 0.5))):
        worst = [load(f"E_ward_recovery/agent_{a}.json")["R1 gate"]["worst"]["gap"] for a in f]
        show(f"Worst gap in the 40 training settings, trained on {kind} (points)", (min(worst), max(worst)), paper)
    audit = load("E_ward_recovery/audit_grid_and_stuck_sensor.json")
    show("The same two posterior-trained models against interval midpoints, worst gap (points)",
         round(max(d[a] - d["both fixed"] for d in audit.values() if isinstance(d, dict) and "both fixed" in d for a in ("agent 4242", "agent 4243")), 1), 2.0)


if __name__ == "__main__":
    for part in (section_24, section_25, section_26, section_27, section_3, appendices):
        part()
    print("\nEvery number above matches the paper.")
