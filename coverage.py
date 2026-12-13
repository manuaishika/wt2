"""Coverage of 95% intervals on REAL eval data with few problems (Bowyer et al. test only on simulation).

Treat the full 250-problem MGSM result as the population. Draw G problems (all their
languages) without replacement, build an interval, and record whether it contains the
full-data mean. A correct 95% interval should contain it ~95% of the time.
Caveat: sampling without replacement from 250 inflates coverage as G grows; we report
G <= 20, where the finite-population factor sqrt(1 - G/250) is >= 0.96.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import betabinom


def bayes_clustered_ci(S_t, N_t, rng, K=10_000):
    """Bowyer et al. Snippet 4: Beta-Binomial clustered model, importance sampling from the prior."""
    thetas = rng.beta(1, 1, size=(K, 1))
    ds = rng.gamma(1, 1, size=(K, 1))
    lw = betabinom(N_t, ds * thetas, ds * (1 - thetas)).logpmf(S_t).sum(-1)
    w = np.exp(lw - lw.max()); w /= w.sum()
    post = thetas[rng.choice(K, size=K, replace=True, p=w), 0]
    return np.percentile(post, [2.5, 97.5])


def coverage_study(df, Gs=(10, 20), R=2000, seed=0, binary_k=0):
    """df: one row per answer. Uses a single sample per question (k == binary_k) so scores are 0/1,
    which the Beta-Binomial model requires."""
    rng = np.random.default_rng(seed)
    d = df[df.k == binary_k][["question_id", "lang", "correct"]]
    wide = d.pivot(index="question_id", columns="lang", values="correct")
    m_lang = wide.shape[1]
    full = wide.values.mean()
    rows = []
    for G in Gs:
        hit = dict(naive_clt=0, clustered_clt=0, clustered_t=0, cluster_bootstrap=0, bayes_betabinom=0)
        width = {k: 0.0 for k in hit}
        for _ in range(R):
            q = rng.choice(wide.index, G, replace=False)
            X = wide.loc[q].values                      # G x m binary
            s = X.ravel(); n = s.size; mu = s.mean()
            se_n = s.std(ddof=1) / np.sqrt(n)
            csum = (X - mu).sum(axis=1)
            se_c = np.sqrt((csum ** 2).sum()) / n * np.sqrt(G / (G - 1))
            cis = {
                "naive_clt": (mu - 1.96 * se_n, mu + 1.96 * se_n),
                "clustered_clt": (mu - 1.96 * se_c, mu + 1.96 * se_c),
                "clustered_t": (mu - stats.t.ppf(.975, G - 1) * se_c, mu + stats.t.ppf(.975, G - 1) * se_c),
            }
            bs = X.mean(axis=1)[rng.integers(0, G, (1000, G))].mean(axis=1)
            cis["cluster_bootstrap"] = tuple(np.percentile(bs, [2.5, 97.5]))
            cis["bayes_betabinom"] = tuple(bayes_clustered_ci(X.sum(axis=1), np.full(G, m_lang), rng, K=4000))
            for k, (lo, hi) in cis.items():
                hit[k] += lo <= full <= hi
                width[k] += hi - lo
        rows.append(dict(G=G, n_answers=G * m_lang, **{f"cov_{k}": v / R for k, v in hit.items()},
                         **{f"width_pp_{k}": 100 * v / R for k, v in width.items()}))
    return pd.DataFrame(rows)
