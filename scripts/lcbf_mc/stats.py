"""Goodness-of-fit statistics (ASHRAE Guideline 14 conventions; n denominators stated)."""
import numpy as np
from scipy import stats as st

def gof(sim, meas, p=0):
    s, m = np.asarray(sim, float), np.asarray(meas, float)
    n = len(m); e = s - m; mb = m.mean()
    rmse = np.sqrt(np.sum(e**2) / (n - p))
    out = dict(n=n, mean_meas=mb, MBE=e.mean(), MAE=np.abs(e).mean(), RMSE=rmse,
               NMBE=100 * e.sum() / ((n - p) * mb), CVRMSE=100 * rmse / mb,
               R2=1 - np.sum(e**2) / np.sum((m - mb) ** 2),            # manuscript Eq. (16): 1 - SSE/SST
               r2_corr=(np.corrcoef(s, m)[0, 1] ** 2) if np.std(s) > 0 and np.std(m) > 0 else np.nan,
               NSE=1 - np.sum(e**2) / np.sum((m - mb) ** 2))
    return out

def kendall(a, b):
    return st.kendalltau(a, b).statistic
