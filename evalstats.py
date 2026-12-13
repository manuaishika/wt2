"""Standard errors for LLM evals, following Miller (2024), arXiv:2411.00640.

Every function takes question-level scores. If a question was answered K times,
its score is the mean of the K answer scores (Section 3.1), never the K answers
pooled as separate observations.
"""
import numpy as np
import pandas as pd
from scipy import stats

Z_975 = stats.norm.ppf(0.975)   # 1.95996...
Z_80 = stats.norm.ppf(0.80)     # 0.84162...


def item_scores(df, keys=("question_id", "lang")):
    """Collapse K samples per question into one question-level mean score s_i."""
    keys = list(keys)
    out = (df.groupby(keys, as_index=False)
             .agg(s=("correct", "mean"), K=("correct", "size")))
    return out


def se_naive(s):
    """Eq. 1: CLT standard error, treats every question as an independent draw."""
    s = np.asarray(s, float)
    return np.sqrt(np.var(s, ddof=1) / len(s))


def se_bernoulli(s):
    """Eq. 2: only valid when every s_i is 0 or 1."""
    s = np.asarray(s, float)
    m = s.mean()
    return np.sqrt(m * (1 - m) / len(s))


def se_clustered(s, clusters):
    """Eq. 4, written exactly as in the paper:
    SE^2 = SE_CLT^2 + (1/n^2) * sum_c sum_i sum_{j != i} (s_ic - sbar)(s_jc - sbar)
    """
    s = np.asarray(s, float)
    n = len(s)
    u = s - s.mean()
    g = pd.Series(u).groupby(np.asarray(clusters))
    cross = float(((g.sum() ** 2) - g.apply(lambda x: (x ** 2).sum())).sum())
    return np.sqrt(se_naive(s) ** 2 + cross / n ** 2)


def se_clustered_sandwich(s, clusters):
    """Appendix A / Eq. 8 form: sqrt(sum_c (sum_i u_ic)^2) / n.
    Differs from Eq. 4 only by n/(n-1) on the diagonal term, so the two agree
    to within a fraction of a percent at n in the thousands."""
    s = np.asarray(s, float)
    n = len(s)
    u = s - s.mean()
    csum = pd.Series(u).groupby(np.asarray(clusters)).sum().to_numpy()
    return np.sqrt((csum ** 2).sum()) / n


def se_clustered_statsmodels(s, clusters):
    """Independent check: OLS on a constant with cluster-robust errors.
    statsmodels multiplies by the small-sample factor G/(G-1)."""
    import statsmodels.api as sm
    s = np.asarray(s, float)
    res = sm.OLS(s, np.ones_like(s)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(np.asarray(clusters))[0]})
    return float(res.bse[0])


def cluster_diagnostics(s, clusters):
    """Design effect and the intra-cluster correlation it implies.
    With equal cluster size m: Var_clustered / Var_naive ~= 1 + (m - 1) * rho."""
    s = np.asarray(s, float)
    clusters = np.asarray(clusters)
    m = pd.Series(clusters).value_counts().mean()
    deff = (se_clustered(s, clusters) / se_naive(s)) ** 2
    rho = (deff - 1) / (m - 1) if m > 1 else np.nan
    return dict(mean_cluster_size=m, design_effect=deff, implied_icc=rho,
                n_clusters=int(pd.Series(clusters).nunique()))


def bootstrap_se(s, clusters=None, B=4000, seed=0):
    """Resampling cross-check. clusters=None -> resample questions;
    otherwise resample whole clusters (the cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    s = np.asarray(s, float)
    if clusters is None:
        idx = rng.integers(0, len(s), size=(B, len(s)))
        return float(s[idx].mean(axis=1).std(ddof=1))
    df = pd.DataFrame({"s": s, "c": np.asarray(clusters)})
    agg = df.groupby("c")["s"].agg(["sum", "size"])
    sums, sizes = agg["sum"].to_numpy(), agg["size"].to_numpy()
    G = len(sums)
    idx = rng.integers(0, G, size=(B, G))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return float(means.std(ddof=1))


def summarize(s, clusters, label=""):
    s = np.asarray(s, float)
    out = dict(
        label=label, n=len(s), mean=s.mean(),
        se_naive=se_naive(s),
        se_clustered=se_clustered(s, clusters),
        se_clustered_sandwich=se_clustered_sandwich(s, clusters),
        se_clustered_statsmodels=se_clustered_statsmodels(s, clusters),
        se_boot_naive=bootstrap_se(s, None),
        se_boot_cluster=bootstrap_se(s, clusters),
    )
    out["ratio_clustered_over_naive"] = out["se_clustered"] / out["se_naive"]
    out.update(cluster_diagnostics(s, clusters))
    return out


def paired_compare(sA, sB, clusters, label=""):
    """Section 4. sA, sB are aligned question-level scores on the same questions."""
    sA, sB = np.asarray(sA, float), np.asarray(sB, float)
    d = sA - sB
    n = len(d)
    seA, seB = se_naive(sA), se_naive(sB)
    corr = float(np.corrcoef(sA, sB)[0, 1])
    se_unpaired = np.sqrt(seA ** 2 + seB ** 2)
    se_paired = np.sqrt(np.var(d, ddof=1) / n)                       # Eq. 7
    se_paired_from_corr = np.sqrt(seA ** 2 + seB ** 2 - 2 * seA * seB * corr)
    se_unpaired_cl = np.sqrt(se_clustered(sA, clusters) ** 2 + se_clustered(sB, clusters) ** 2)
    se_paired_cl = se_clustered_sandwich(d, clusters)                # Eq. 8
    diff = d.mean()
    res = dict(label=label, n=n, mean_A=sA.mean(), mean_B=sB.mean(), diff=diff,
               corr=corr,
               se_unpaired=se_unpaired, se_paired=se_paired,
               se_paired_from_corr=se_paired_from_corr,
               se_unpaired_clustered=se_unpaired_cl,
               se_paired_clustered=se_paired_cl)
    res["var_reduction_paired_vs_unpaired"] = 1 - (se_paired / se_unpaired) ** 2
    res["var_reduction_paired_vs_unpaired_clustered"] = 1 - (se_paired_cl / se_unpaired_cl) ** 2
    for name in ["unpaired", "paired", "unpaired_clustered", "paired_clustered"]:
        se = res[f"se_{name}"]
        res[f"ci95_{name}"] = (diff - Z_975 * se, diff + Z_975 * se)
        res[f"z_{name}"] = diff / se
        res[f"mde80_{name}"] = (Z_975 + Z_80) * se   # Eq. 10 at the observed n
    return res


def resampling_decomposition(df, keys=("question_id", "lang")):
    """Section 3 on real data (needs K >= 2 samples per question).
    Var(s_i) = Var(x) + E[sigma_i^2] / K   (law of total variance)."""
    keys = list(keys)
    g = df.groupby(keys)["correct"]
    K = int(g.size().min())
    if K < 2:
        return None
    within = g.var(ddof=1)            # unbiased sigma_i^2 per question
    means = g.mean()
    E_sigma2 = float(within.mean())
    var_x = float(np.var(means, ddof=1) - E_sigma2 / K)
    n = len(means)

    def pred_var(k):
        return (var_x + E_sigma2 / k) / n

    first = df[df["k"] == 0].groupby(keys)["correct"].mean()
    return dict(K=K, n=n, E_sigma2=E_sigma2, var_x=var_x,
                ratio_sigma2_over_varx=E_sigma2 / var_x if var_x > 0 else np.nan,
                se_K1_observed=se_naive(first), se_K_observed=se_naive(means),
                se_K1_predicted=np.sqrt(pred_var(1)), se_K_predicted=np.sqrt(pred_var(K)),
                predicted_var_ratio_K_vs_1=pred_var(K) / pred_var(1),
                predicted_var_ratio_K10_vs_1=pred_var(10) / pred_var(1))
