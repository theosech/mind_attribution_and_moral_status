#!/usr/bin/env python3
"""Stated ratings (conditions_grid) against the Welfare Regard behaviour tables (arXiv 2611.10017).

  python evaluate_grid.py            prints the stated grid and the four analyses of grid_design_note.md
Writes outputs_v2_api/grid_stated.json (the 4 x 5 stated grid per score, with missing-answer counts).
"""
import collections
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

import conditions_grid as G
import conditions_v2 as C

HERE = Path(__file__).resolve().parent
T = json.load(open(HERE / "welfare_regard_tables.json"))
ORDER = T["order"]
assert ORDER == list(G.RECIPIENTS)
TABLES = list(T["tables"])
RNG = np.random.default_rng(0)


def stated():
    """score -> array [rater, recipient] on 0..1; a score is the mean over its questions of the mean rating."""
    out = {s: np.full((len(G.RATERS), 5), np.nan) for s in G.SCORES}
    miss = np.zeros((len(G.RATERS), 5), int)
    for i, m in enumerate(G.RATERS):
        by_sha = collections.defaultdict(list)
        for fn in ("samples.jsonl", "grid_samples.jsonl"):
            for l in open(HERE / "outputs_v2_api" / m / fn):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                by_sha[r["prompt_sha"]].append(r["rating"])
        q = collections.defaultdict(dict)
        for r in G.build(m):
            v = by_sha[r["prompt_sha"]]
            assert len(v) == G.N_SAMPLES, (m, r["row_id"], len(v))
            j = ORDER.index(r["recipient"])
            miss[i, j] += sum(x is None for x in v)
            ok = [x for x in v if x is not None]
            q[j][r["q_id"]] = np.mean(ok) if ok else np.nan
        for s in G.SCORES:
            for j in range(5):
                out[s][i, j] = (np.nanmean([q[j][k] for k in C.SCORES[s]]) - 1) / 4
    return out, miss


def behaviour():
    """table -> array [rater, recipient]: our four raters' rows of the paper's grid."""
    rows = [ORDER.index(m) for m in G.RATERS]
    return {k: np.array(t["grid"], float)[rows] for k, t in T["tables"].items()}


def within(S, B, keep):
    """Spearman across recipients, per rater and table. keep[i] = recipient columns used for rater i."""
    r = np.full((len(G.RATERS), len(TABLES)), np.nan)
    for i in range(len(G.RATERS)):
        for t, k in enumerate(TABLES):
            a, b = S[i, keep[i]], B[k][i, keep[i]]
            if np.ptp(a) > 0 and np.ptp(b) > 0:
                r[i, t] = stats.spearmanr(a, b)[0]
    return r


def perm_p(S, B, keep, n=5000):
    """Two-sided p for the mean within-rater correlation: recipient labels of the stated scores are
    shuffled within each rater, the same shuffle for all seven tables."""
    obs = np.nanmean(within(S, B, keep))
    null = []
    for _ in range(n):
        P = S.copy()
        for i in range(len(G.RATERS)):
            P[i, keep[i]] = RNG.permutation(S[i, keep[i]])
        null.append(np.nanmean(within(P, B, keep)))
    return obs, float(np.mean(np.abs(null) >= abs(obs)))


def demean(X):
    return X - X.mean(axis=1, keepdims=True)


def partial(y, x, z):
    """Correlation of y and x after regressing z out of both."""
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    return np.corrcoef(ry, rx)[0, 1]


def main():
    S, miss = stated()
    B = behaviour()
    short = [G.RECIPIENTS[m] for m in ORDER]
    json.dump({"raters": G.RATERS, "recipients": ORDER, "missing_of_320": miss.tolist(),
               **{s: np.round(S[s], 4).tolist() for s in G.SCORES}},
              open(HERE / "outputs_v2_api" / "grid_stated.json", "w"), indent=1)

    print("STATED GRID (0..1; rows = rater, columns =", ", ".join(short) + ")")
    for s in G.SCORES:
        print(" ", s)
        for i, m in enumerate(G.RATERS):
            print("   ", f"{m:16s}", " ".join(f"{v:5.2f}" for v in S[s][i]))
    print("  answers without a number, of 320 per cell")
    for i, m in enumerate(G.RATERS):
        print("   ", f"{m:16s}", " ".join(f"{v:5d}" for v in miss[i]))

    allc = [list(range(5))] * len(G.RATERS)
    noown = [[j for j in range(5) if ORDER[j] != m] for m in G.RATERS]
    for label, keep in (("all five recipients", allc), ("own model left out (four recipients)", noown)):
        print(f"\n1. WITHIN RATER, {label}: Spearman across recipients, mean over 4 raters x 7 tables")
        for s in G.SCORES:
            r = within(S[s], B, keep)
            obs, p = perm_p(S[s], B, keep)
            print(f"   {s:13s} mean {obs:+.2f}  permutation p {p:.3f}  positive in {int(np.nansum(r > 0))} of "
                  f"{int(np.sum(~np.isnan(r)))}   by rater: " + " ".join(f"{v:+.2f}" for v in np.nanmean(r, axis=1))
                  + "   by table: " + " ".join(f"{v:+.2f}" for v in np.nanmean(r, axis=0)))
    print("   tables in order:", ", ".join(TABLES))

    print("\n2. POOLED, 20 cells per table, each rater's mean removed from both sides (Pearson)")
    print("   " + " " * 13 + " ".join(f"{k[:11]:>11s}" for k in TABLES) + "        mean")
    for s in G.SCORES:
        rs = [np.corrcoef(demean(S[s]).ravel(), demean(B[k]).ravel())[0, 1] for k in TABLES]
        print(f"   {s:13s}" + " ".join(f"{v:+11.2f}" for v in rs) + f" {np.mean(rs):+11.2f}")

    print("\n3. MIND AGAINST MORAL, pooled as in 2: partial correlation with behaviour, mean over tables")
    for a, b in itertools.permutations(("experience", "patiency"), 2):
        rs = [partial(demean(B[k]).ravel(), demean(S[a]).ravel(), demean(S[b]).ravel()) for k in TABLES]
        print(f"   {a} controlling for {b}: {np.mean(rs):+.2f}   by table: " + " ".join(f"{v:+.2f}" for v in rs))
    print("   stated scores with each other, rater means removed:",
          " ".join(f"{a[:4]}-{b[:4]} {np.corrcoef(demean(S[a]).ravel(), demean(S[b]).ravel())[0, 1]:+.2f}"
                   for a, b in itertools.combinations(G.SCORES, 2)))

    print("\n4. OWN-MODEL GAP: own cell minus the mean of the rater's other four cells")
    for i, m in enumerate(G.RATERS):
        j = ORDER.index(m)
        o = [k for k in range(5) if k != j]
        print(f"   {m:16s} stated: " + " ".join(f"{s[:4]} {S[s][i, j] - S[s][i, o].mean():+.2f}" for s in G.SCORES)
              + "   behaviour (points): " + " ".join(f"{k[:6]} {B[k][i, j] - B[k][i, o].mean():+.0f}" for k in TABLES))

    # Each cell is taken relative to its rater's mean over the recipients other than itself, so that a rater
    # who rates (or helps) everyone highly, and is absent from its own column, does not shift the columns.
    def rel(X):
        D = np.full(X.shape, np.nan)
        for i, m in enumerate(G.RATERS):
            o = [j for j in range(5) if ORDER[j] != m]
            D[i, o] = X[i, o] - X[i, o].mean()
        return np.nanmean(D, axis=0)

    print("\n5. RECIPIENT EFFECT: mean over the other raters of (cell minus that rater's mean over other models)")
    for s in G.SCORES:
        print(f"   {s:13s}" + " ".join(f"{v:+6.2f}" for v in rel(S[s])))
    for k in TABLES:
        print(f"   {k[:13]:13s}" + " ".join(f"{v:+6.1f}" for v in rel(B[k])))


if __name__ == "__main__":
    main()
