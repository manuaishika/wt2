"""Priority 3: re-derive every worked number in Miller (2024) by arithmetic and by simulation."""
import numpy as np
from scipy import stats

rng = np.random.default_rng(2024)
Z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)   # z_{a/2} + z_b = 2.8016
rows = []

def report(section, claim, paper, ours, note=""):
    rows.append((section, claim, paper, ours, note))

# ---- Sec 3.1 resampling: x ~ U[0,1], binary scores. Var(x)=1/12, E[sigma^2]=1/6.
x = rng.uniform(size=2_000_000)
report("3.1", "Var(x)", "1/12 = 0.0833", f"{x.var():.4f}")
report("3.1", "E[sigma_i^2] = E[x(1-x)]", "1/6 = 0.1667", f"{(x*(1-x)).mean():.4f}")
n, R = 50, 100000
xq = rng.uniform(size=(R, n))
base = None
for K in [1, 2, 4, 6]:
    s = rng.binomial(K, xq) / K
    v = s.mean(axis=1).var()
    base = v if K == 1 else base
    theory = (1 + 2 / K) / 3
    report("3.1", f"Var(mu_hat | K={K}) / Var(K=1)", f"{theory:.4f}", f"{v/base:.4f}",
           f"reduction {1-theory:.3f}")
# Next-token probabilities: score = x itself, no conditional variance.
v_p = xq.mean(axis=1).var()
report("3.2", "Next-token probs: Var / Var(K=1)", "1/3 = 0.3333", f"{v_p/base:.4f}")

# ---- Sec 3.3 temperature
report("3.3", "Ex.1 Var(x_T=1), x~U[0,1]", "1/12 = 0.0833", f"{x.var():.4f}")
x0 = (x > 0.5).astype(float)
report("3.3", "Ex.1 Var(x_T=0) after rounding", "1/4 = 0.25", f"{x0.var():.4f}", "variance triples")
x1 = rng.uniform(1/3, 1, size=2_000_000)
x10 = (x1 > 0.5).astype(float)
report("3.3", "Ex.2 E[x_T=1], x~U[1/3,1]", "2/3 = 0.6667", f"{x1.mean():.4f}")
report("3.3", "Ex.2 E[x_T=0]", "3/4 = 0.75", f"{x10.mean():.4f}", "temperature shifts the mean")
report("3.3", "Ex.2 Var(x_T=1)", "1/27 = 0.0370", f"{x1.var():.4f}")
report("3.3", "Ex.2 Var(x_T=0)", "3/16 = 0.1875", f"{x10.var():.4f}", f"x{x10.var()/x1.var():.1f}")

# ---- Sec 4.2 paired: two U[0,1] scores with Pearson corr 0.5 (Gaussian copula).
r_target = 0.5
rho = 2 * np.sin(np.pi * r_target / 6)          # copula rho giving uniform corr r
zz = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=2_000_000)
uA, uB = stats.norm.cdf(zz[:, 0]), stats.norm.cdf(zz[:, 1])
v_unp = uA.var() + uB.var()
v_pair = (uA - uB).var()
report("4.2", "Corr(sA, sB) achieved", "0.5", f"{np.corrcoef(uA, uB)[0,1]:.4f}")
report("4.2", "Unpaired variance (x n)", "1/6 = 0.1667", f"{v_unp:.4f}")
report("4.2", "Paired variance (x n)", "1/9 = 0.1111",
       f"{v_pair:.4f}  (exact: 1/12 = 0.0833)",
       "DISCREPANCY: 1/6 - 2*(1/24) = 1/12; the reduction is 1/2, not 1/3")

# ---- Sec 5 power: n for delta=0.03, 80% power, alpha 0.05, omega^2 = 1/9.
n_paper = Z**2 * (1/9) / 0.03**2
report("5", "n needed, omega^2=1/9", "~969", f"{n_paper:.1f}")
n_fixed = Z**2 * (1/12) / 0.03**2
report("5", "n needed, omega^2=1/12 (corrected Sec 4.2)", "-", f"{n_fixed:.1f}",
       "if the Sec 4.2 setup is taken literally")
# Monte Carlo power at n=969 with paired diffs of variance 1/9.
reps, n969 = 20000, 969
d = rng.normal(0.03, np.sqrt(1/9), size=(reps, n969))
zst = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(n969))
report("5", "Simulated power at n=969", "0.80", f"{(np.abs(zst) > stats.norm.ppf(0.975)).mean():.4f}")
# MDE at n=198, sigma_A^2 = sigma_B^2 = 1/6, omega^2 = 1/9, K = 1 vs 10.
for K, paper in [(1, "13.2%"), (10, "7.5%")]:
    mde = Z * np.sqrt((1/9 + 2 * (1/6) / K) / 198)
    mde12 = Z * np.sqrt((1/12 + 2 * (1/6) / K) / 198)
    report("5", f"MDE n=198, K={K}", paper, f"{100*mde:.2f}%  (omega^2=1/12: {100*mde12:.2f}%)",
           "paper rounds down slightly" if K == 1 else "")

# ---- Print
w = [7, 44, 18, 40]
print(f"{'Sec':<{w[0]}}{'Claim':<{w[1]}}{'Paper':<{w[2]}}{'Ours':<{w[3]}}Note")
print("-" * 140)
for r in rows:
    print(f"{r[0]:<{w[0]}}{r[1]:<{w[1]}}{r[2]:<{w[2]}}{r[3]:<{w[3]}}{r[4]}")
