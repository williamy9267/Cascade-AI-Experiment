"""Positive exponential approximation of the common power-law Hawkes kernel.

The 20 fixed decay rates are also the policy's event-history filter bank.
The simulator and the full-information HJB use the same fitted weights.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import nnls

K = 20
BETAS = np.arange(1, K + 1, dtype=float) / 4.

@lru_cache(maxsize=1)
def fit_lift():
 age=np.unique(np.r_[np.linspace(0,8,1601),np.geomspace(1e-5,8,1600)])
 truth=(1+2*age)**-1.5
 weights=nnls(np.exp(-age[:,None]*BETAS)/truth[:,None],np.ones(len(age)),maxiter=1600)[0]
 audit=np.unique(np.r_[np.linspace(0,8,20001),np.geomspace(1e-7,8,20000)])
 exact=(1+2*audit)**-1.5;pred=np.exp(-audit[:,None]*BETAS)@weights
 return weights,dict(max_relative_error=float(abs(pred/exact-1).max()),
  rms_relative_error=float(np.mean((pred/exact-1)**2)**.5),
  integrated_absolute_error=float(np.trapezoid(abs(pred-exact),audit)),
  finite_horizon_mass_fitted=float(np.sum(weights*(-np.expm1(-8*BETAS))/BETAS)),
  finite_horizon_mass_true=float(1-17**-.5),infinite_mass_fitted=float(np.sum(weights/BETAS)),infinite_mass_true=1.,
  absolute_at_zero_error=float(abs(weights.sum()-1)),
  bank='Exactly beta_k=k/4 for k=1,...,20; identical to the RL history bank; no extra filters.',
  age_domain=[0.,8.],terms=K,beta=BETAS.tolist(),weights=weights.tolist())
