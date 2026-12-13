"""Wang (2026) noise decomposition, extended with Miller's (2024) clustered correction.

Wang: Var_total = data variance Var_x[E_eps[A-B]] + prediction variance E_x[Var_eps[A-B]].
Wang's data variance treats questions as independent; his Limitations section says the
clustered correction is not considered. Here the data variance is also computed with
questions clustered by problem (all translations of one MGSM problem = one cluster).

Prediction noise is NOT clustered: sampling seeds are independent across questions
(Wang, Appendix A.1), so only the data term picks up the within-problem correlation.
"""
import numpy as np
import pandas as pd

KEYS = ["question_id", "lang"]


def _per_item(df):
    g = df.groupby(KEYS)["correct"]
    out = g.agg(mean="mean", var=lambda x: x.var(ddof=1), K="size").reset_index()
    return out


def decompose_single(df):
    """One model. Needs K >= 2 samples per question."""
    it = _per_item(df)
    K = int(it.K.min()); n = len(it)
    assert K >= 2, "need K >= 2"
    pred = it["var"].mean()                              # E_x[Var_eps[A]], per single answer
    data_iid = it["mean"].var(ddof=0) - pred / K         # Wang Table 1 with small-K correction
    u = it["mean"] - it["mean"].mean()
    csum = u.groupby(it.question_id).sum()
    se2_cl_mean = (csum ** 2).sum() / n ** 2             # clustered SE^2 of the K-averaged mean
    data_cl = n * se2_cl_mean - pred / K                 # per-question-equivalent clustered data variance
    return _report(n, K, pred, data_iid, data_cl)


def decompose_paired(dfA, dfB):
    """Two models on the same questions. Needs K >= 2 for both (Wang Table 2)."""
    a, b = _per_item(dfA), _per_item(dfB)
    m = a.merge(b, on=KEYS, suffixes=("_A", "_B"))
    KA, KB = int(m.K_A.min()), int(m.K_B.min())
    assert KA >= 2 and KB >= 2, "paired decomposition needs K >= 2 for both models"
    n = len(m)
    d = m.mean_A - m.mean_B
    pred = (m.var_A + m.var_B).mean()                     # E_x[Var_eps[A - B]], one answer each
    bcorr = m.var_A.mean() / KA + m.var_B.mean() / KB     # prediction noise left in the K-averages
    data_iid = d.var(ddof=0) - bcorr
    u = d - d.mean()
    csum = u.groupby(m.question_id).sum()
    data_cl = n * (csum ** 2).sum() / n ** 2 - bcorr
    r = _report(n, (KA, KB), pred, data_iid, data_cl)
    r["diff"] = d.mean()
    return r


def _report(n, K, pred, data_iid, data_cl):
    se = lambda v: np.sqrt(max(v, 0) / n)
    r = dict(n=n, K=K,
             pred_var=pred, data_var_iid=data_iid, data_var_clustered=data_cl,
             se_pred_1answer=se(pred), se_data_iid=se(data_iid), se_data_clustered=se(data_cl),
             ratio_data_over_pred_iid=data_iid / pred, ratio_data_over_pred_clustered=data_cl / pred)
    # What averaging can buy: total SE with 1 answer per question vs infinitely many (data noise only)
    for kind in ["iid", "clustered"]:
        dv = r[f"data_var_{kind}"]
        r[f"se_total_K1_{kind}"] = se(dv + pred)
        r[f"se_floor_Kinf_{kind}"] = se(dv)
        r[f"max_se_reduction_from_averaging_{kind}"] = 1 - np.sqrt(max(dv, 0) / (dv + pred))
    return r
