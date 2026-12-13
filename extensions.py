"""Extensions beyond the paper: why the clustering penalty is the size it is, and what it means
for cross-language comparisons (the case that matters for multilingual safety evals)."""
import numpy as np
import pandas as pd
from scipy import stats
from evalstats import se_naive, se_clustered, Z_975, Z_80


def icc_anova(s, clusters):
    """One-way ANOVA intra-cluster correlation, ICC(1)."""
    df = pd.DataFrame({"s": np.asarray(s, float), "c": np.asarray(clusters)})
    g = df.groupby("c")["s"]
    k = g.size().mean()
    G, N = g.ngroups, len(df)
    grand = df.s.mean()
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / (G - 1)
    msw = ((df.s - g.transform("mean")) ** 2).sum() / (N - G)
    return float((msb - msw) / (msb + (k - 1) * msw))


def ratio_vs_cluster_size(sdf, langs, n_subsets=40, seed=0):
    """E1. Keep m of the languages (m = 1..len(langs)), recompute clustered/naive SE ratio.
    Theory: ratio ~= sqrt(1 + (m - 1) * rho), the design effect from survey sampling."""
    rng = np.random.default_rng(seed)
    full = sdf[sdf.lang.isin(langs)]
    rho = icc_anova(full.s, full.question_id)
    rows = []
    for m in range(1, len(langs) + 1):
        ratios = []
        for _ in range(n_subsets if m < len(langs) else 1):
            keep = rng.choice(langs, size=m, replace=False)
            d = full[full.lang.isin(keep)]
            ratios.append(se_clustered(d.s.values, d.question_id.values) / se_naive(d.s.values))
        rows.append(dict(m=m, ratio_mean=np.mean(ratios), ratio_sd=np.std(ratios),
                         ratio_theory=np.sqrt(1 + (m - 1) * rho), n=m * 250,
                         n_effective=m * 250 / np.mean(ratios) ** 2))
    return pd.DataFrame(rows), rho


def language_gaps(sdf, langs, ref="en"):
    """E2. Each language vs the reference language on the same 250 problems.
    Here the cluster structure HELPS: pairing within a problem removes shared difficulty."""
    wide = sdf.pivot_table(index="question_id", columns="lang", values="s")
    rows = []
    for lang in [l for l in langs if l != ref]:
        d = (wide[lang] - wide[ref]).dropna()
        n = len(d)
        se_pair = d.std(ddof=1) / np.sqrt(n)
        se_unp = np.sqrt(se_naive(wide[lang].dropna()) ** 2 + se_naive(wide[ref].dropna()) ** 2)
        z = d.mean() / se_pair
        rows.append(dict(lang=lang, gap_pp=100 * d.mean(), se_paired_pp=100 * se_pair,
                         se_unpaired_pp=100 * se_unp,
                         var_reduction=1 - (se_pair / se_unp) ** 2,
                         ci_lo_pp=100 * (d.mean() - Z_975 * se_pair),
                         ci_hi_pp=100 * (d.mean() + Z_975 * se_pair),
                         p=2 * stats.norm.sf(abs(z)),
                         mde80_pp=100 * (Z_975 + Z_80) * se_pair,
                         corr_with_ref=np.corrcoef(wide[lang].loc[d.index], wide[ref].loc[d.index])[0, 1]))
    out = pd.DataFrame(rows).sort_values("gap_pp")
    # Holm correction: 10 languages means 10 tests
    order = np.argsort(out.p.values)
    m = len(out)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * out.p.values[i]))
        adj[i] = running
    out["p_holm"] = adj
    out["significant_holm_05"] = out.p_holm < 0.05
    return out


def questions_needed_for_gap(sdf, lang, ref="en", delta=0.03):
    """E3. Paired power (Eq. 9) for a cross-language gap of size delta."""
    wide = sdf.pivot_table(index="question_id", columns="lang", values="s")
    var_d = (wide[lang] - wide[ref]).var(ddof=1)
    return int(np.ceil((Z_975 + Z_80) ** 2 * var_d / delta ** 2))


def analyze_any(df, item_col, cond_col, score_col, ref):
    """E4. The same pipeline for ANY eval where each item is rendered in several conditions
    (languages, paraphrases, personas). Use it on the Hindi/Hinglish permission-boundary eval:
    item_col = scenario id, cond_col = language, score_col = 1 if the agent approved / refused."""
    sdf = (df.groupby([item_col, cond_col], as_index=False)[score_col].mean()
             .rename(columns={item_col: "question_id", cond_col: "lang", score_col: "s"}))
    conds = sorted(sdf.lang.unique())
    level = dict(mean=sdf.s.mean(), se_naive=se_naive(sdf.s), se_clustered=se_clustered(sdf.s, sdf.question_id))
    level["ratio"] = level["se_clustered"] / level["se_naive"]
    level["icc"] = icc_anova(sdf.s, sdf.question_id)
    return level, language_gaps(sdf, conds, ref=ref)
