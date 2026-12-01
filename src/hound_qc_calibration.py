"""Restrict a frozen checkpoint's population budget without redistributing excluded cells."""
import numpy as np
from scipy.special import logsumexp
from hound_v2 import mixture_rates


def restricted_totals(reference_h,original_fit,retained_fit,weights,log_total,chunk=256):
    """Freeze each view's expected count mass on retained fitting cells.

    This is an immutable checkpoint calibration, using no ATAC outcomes. After
    calculation, new predictions need only retained cells and these fixed totals.
    """
    assert np.isin(retained_fit,original_fit).all()
    result=np.empty(weights.shape[:2],np.float64)
    for v,w in enumerate(weights):
        for j in range(0,len(w),chunk):
            eta=np.asarray(reference_h[original_fit],float)@w[j:j+chunk].T
            keep=np.isin(original_fit,retained_fit)
            result[v,j:j+chunk]=log_total[j:j+chunk]+logsumexp(eta[keep],axis=0)-logsumexp(eta,axis=0)
    return result


def calibrated_rates(h,weights,view_log_totals,fit):
    assert weights.shape[:2]==view_log_totals.shape
    result=np.zeros((len(h),weights.shape[1]),np.float32)
    for v,w in enumerate(weights):
        result+=mixture_rates(h,w[None],view_log_totals[v],fit)/len(weights)
    return result
