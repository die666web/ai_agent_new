from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def check_orthogonality(new_sig: pd.DataFrame, memory_bank: list[pd.DataFrame]) -> float:
    """Check max Spearman correlation between a new signal and accepted prior signals.
    
    Inputs are DataFrames with at least: 'datetime', 'symbol', 'factor'.
    Returns a float from 0.0 to 1.0 representing the max absolute correlation.
    """
    if not memory_bank or new_sig.empty:
        return 0.0
        
    new_idx = new_sig.set_index(["datetime", "symbol"])["factor"]
    new_flat = new_idx.values.flatten()
    new_flat = new_flat[~np.isnan(new_flat)]
    
    max_corr = 0.0
    for ex_sig in memory_bank:
        ex_idx = ex_sig.set_index(["datetime", "symbol"])["factor"]
        # Align index to new_idx
        ex_flat = ex_idx.reindex(new_idx.index).values.flatten()
        ex_flat = ex_flat[~np.isnan(ex_flat)]
        
        n = min(len(new_flat), len(ex_flat))
        if n < 50:
            continue
            
        corr, _ = spearmanr(new_flat[:n], ex_flat[:n])
        if not np.isnan(corr):
            max_corr = max(max_corr, abs(corr))
            
    return round(float(max_corr), 4)
