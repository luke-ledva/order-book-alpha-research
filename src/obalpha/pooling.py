"""Cross-session summaries. Each session is analysed separately (its own chronological split); pooling only reports
how consistent the per-session estimates are. It does not treat sessions as one long series, because the gap between
sessions is unobserved.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def pool_hypothesis_tests(per_session: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for name, df in per_session.items():
        d = df.copy()
        d["session"] = name
        frames.append(d)
    allt = pd.concat(frames, ignore_index=True)
    keys = ["hypothesis", "signal", "horizon_s"]
    rows = []
    for k, g in allt.groupby(keys, sort=False):
        est = g.rho.to_numpy(float)
        ok = np.isfinite(est)
        rows.append({**dict(zip(keys, k)), "sessions": int(ok.sum()),
                     "mean_estimate": float(np.mean(est[ok])) if ok.any() else np.nan,
                     "min_estimate": float(np.min(est[ok])) if ok.any() else np.nan,
                     "max_estimate": float(np.max(est[ok])) if ok.any() else np.nan,
                     "sessions_positive": int((est[ok] > 0).sum()),
                     "sessions_significant_p05": int(((g.p.to_numpy(float) < 0.05) & ok).sum()),
                     "metric": g.metric.iloc[0] if "metric" in g else ""})
    return pd.DataFrame(rows)
