"""
anova.py - analyse the hands-vs-object experiment (experiment.py).

Reads experiment_data/trials.csv (and ratings.csv if present). For every
participant and condition it builds

    time     mean time to a correct command, successful timed trials only (s)
    success  share of timed trials that succeeded (%)
    wrong    mean number of wrong recognitions per timed trial

Then a one-way REPEATED-MEASURES ANOVA across the two conditions
(within-subject factor, hands vs object): F(1, n-1), p, partial eta squared.
With two levels this is identical to the squared paired t-test; both are
printed. A Wilcoxon signed-rank test is added because n is small.

    python anova.py                          reads experiment_data/trials.csv
    python anova.py --trials other.csv
Only measured data are used: nothing is simulated or filled in.
Practice trials are ignored. Needs numpy and scipy (scipy comes with ultralytics).
"""
import argparse
import csv
import math
import os
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "experiment_data")
CONDITIONS = ("hands", "object")


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_participant(rows):
    """{participant: {condition: {"time": s, "success": %, "wrong": n, "trials": k}}} for complete pairs."""
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("phase") != "test":
            continue
        cells[r["participant"]][r["condition"]].append(r)
    out = {}
    for pid, by_cond in cells.items():
        if not all(c in by_cond and by_cond[c] for c in CONDITIONS):
            continue                       # needs both conditions to be a repeated measure
        entry = {}
        for c in CONDITIONS:
            trials = by_cond[c]
            ok = [float(t["time_s"]) for t in trials if t["success"] in ("1", 1, "True")]
            entry[c] = {
                "trials": len(trials),
                "success": 100.0 * len(ok) / len(trials),
                "time": (sum(ok) / len(ok)) if ok else None,
                "wrong": sum(float(t["wrong"]) for t in trials) / len(trials),
            }
        out[pid] = entry
    return out


def rm_anova_two_levels(a, b):
    """One-way repeated-measures ANOVA for two conditions (paired values a, b).

    Returns dict(F, df1, df2, p, eta_p2, t, mean_a, mean_b, ...). Uses the textbook
    sums of squares: SS_condition, SS_subjects, SS_error = SS_total - SS_cond - SS_subj.
    """
    from scipy import stats

    n = len(a)
    if n < 2 or len(b) != n:
        raise ValueError("need at least 2 participants with both conditions")
    data = [list(a), list(b)]                         # k = 2 conditions
    k = 2
    grand = (sum(a) + sum(b)) / (n * k)
    mean_c = [sum(d) / n for d in data]
    ss_cond = n * sum((m - grand) ** 2 for m in mean_c)
    subj = [(a[i] + b[i]) / k for i in range(n)]
    ss_subj = k * sum((s - grand) ** 2 for s in subj)
    ss_total = sum((x - grand) ** 2 for d in data for x in d)
    ss_err = ss_total - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    if ss_err <= 1e-12:
        F, p = (math.inf if ss_cond > 0 else 0.0), (0.0 if ss_cond > 0 else 1.0)
    else:
        F = (ss_cond / df1) / (ss_err / df2)
        p = float(stats.f.sf(F, df1, df2))
    eta = ss_cond / (ss_cond + ss_err) if (ss_cond + ss_err) > 0 else 0.0
    return {"F": F, "df1": df1, "df2": df2, "p": p, "eta_p2": eta, "n": n,
            "mean_a": mean_c[0], "mean_b": mean_c[1],
            "ss_cond": ss_cond, "ss_subj": ss_subj, "ss_err": ss_err}


def describe(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else float("nan")
    return mean, sd


def report_measure(title, unit, pairs):
    """pairs: [(hands_value, object_value)] -> text block."""
    from scipy import stats

    lines = [f"{title}  (n = {len(pairs)})"]
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    for label, vals in (("hands ", a), ("object", b)):
        m, sd = describe(vals)
        lines.append(f"  {label}  M = {m:.2f} {unit}   SD = {sd:.2f}")
    if len(pairs) < 3:
        lines.append("  (too few participants for a meaningful test - collect more data)")
        return "\n".join(lines)
    r = rm_anova_two_levels(a, b)
    t_p = stats.ttest_rel(a, b)
    lines.append(f"  repeated-measures ANOVA: F({r['df1']}, {r['df2']}) = {r['F']:.2f}, "
                 f"p = {r['p']:.4f}, partial eta^2 = {r['eta_p2']:.2f}")
    lines.append(f"  (check: paired t({len(pairs) - 1}) = {t_p.statistic:.2f}, t^2 = {t_p.statistic ** 2:.2f})")
    try:
        w = stats.wilcoxon(a, b)
        lines.append(f"  Wilcoxon signed-rank: W = {w.statistic:.1f}, p = {w.pvalue:.4f}")
    except ValueError:
        lines.append("  Wilcoxon: not defined (all differences are zero)")
    lines.append("  -> " + ("significant at .05" if r["p"] < 0.05 else "no significant difference at .05"))
    return "\n".join(lines)


def analyse(trials_path, ratings_path=None):
    rows = load_rows(trials_path)
    table = per_participant(rows)
    if not table:
        return "No participant has finished both conditions yet."
    pids = sorted(table)
    out = [f"Participants with both conditions: {', '.join(pids)}", ""]
    time_pairs = [(table[p]["hands"]["time"], table[p]["object"]["time"]) for p in pids
                  if table[p]["hands"]["time"] is not None and table[p]["object"]["time"] is not None]
    if time_pairs:
        out += [report_measure("Time to a correct command", "s", time_pairs), ""]
    out += [report_measure("Success rate", "%", [(table[p]["hands"]["success"], table[p]["object"]["success"])
                                                 for p in pids]), ""]
    out += [report_measure("Wrong recognitions per trial", "", [(table[p]["hands"]["wrong"],
                                                                 table[p]["object"]["wrong"]) for p in pids]), ""]
    if ratings_path and os.path.exists(ratings_path):
        rat = defaultdict(dict)
        for r in load_rows(ratings_path):
            if r["participant"] in table:
                rat[r["participant"]][r["condition"]] = (float(r["ease_1to7"]), float(r["effort_1to7"]))
        both = [p for p in pids if all(c in rat[p] for c in CONDITIONS)]
        if both:
            out += [report_measure("Rated ease (1-7, higher = easier)", "", [(rat[p]["hands"][0],
                                                                              rat[p]["object"][0]) for p in both]), ""]
            out += [report_measure("Rated effort (1-7, higher = more tiring)", "", [(rat[p]["hands"][1],
                                                                                    rat[p]["object"][1]) for p in both])]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Repeated-measures ANOVA for the AYATLA experiment")
    ap.add_argument("--trials", default=os.path.join(DATA_DIR, "trials.csv"))
    ap.add_argument("--ratings", default=os.path.join(DATA_DIR, "ratings.csv"))
    args = ap.parse_args()
    if not os.path.exists(args.trials):
        raise SystemExit(f"{args.trials} not found - run the experiment first: "
                         "python run_ayatla.py --experiment P01")
    text = analyse(args.trials, args.ratings)
    print(text)
    out = os.path.join(os.path.dirname(args.trials), "results_summary.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n(saved to {out})")


if __name__ == "__main__":
    main()
