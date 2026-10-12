"""Opt-in robust linear solvers shared by offline calibration experiments.

All backends minimize the same componentwise soft-L1 loss with IRLS weights.
``gram`` is the small normal-equation SVD implementation first used in E39;
``lsmr`` preserves the original sparse reference. The default stays ``lsmr``.
Normal equations square conditioning, so adopting ``gram`` is a caller choice
supported by a numerical comparison for that caller's data and parameterization.
This component does not replace a different nonlinear/GA calibration objective.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr


def robust_linear(design,target,scale=.3,max_irls=15,*,solver="lsmr"):
    """Return coefficients and diagnostics under an explicit IRLS backend.

    ``weights`` are square-root objective weights: a weighted least-square
    solve uses ``weights*design`` and ``weights*target`` together. No centering,
    parameter rescaling, sample pruning or adaptive backend fallback is applied.
    """
    design=sparse.csr_matrix(design,dtype=float)
    target=np.asarray(target,float)
    if target.shape!=(design.shape[0],) or design.shape[0]==0 or design.shape[1]==0:
        raise ValueError("Expected nonempty matrix and a matching one-dimensional target")
    if not np.isfinite(target).all() or not np.isfinite(design.data).all() or not np.isfinite(scale) or scale<=0 or max_irls<1:
        raise ValueError("Finite data and a positive soft-L1 scale/iteration count are required")
    if solver not in ("lsmr","gram"):raise ValueError("Solver must be explicitly lsmr or gram")
    weights=np.ones(len(target));previous=None;last_lsmr=None;converged=False
    for iteration in range(int(max_irls)):
        weighted=design.multiply(weights[:,None]).tocsr()
        rhs=target*weights
        if solver=="lsmr":
            last_lsmr=lsmr(weighted,rhs,atol=1e-11,btol=1e-11,conlim=1e12,
                maxiter=max(300,min(5000,design.shape[1]*8)))
            theta=last_lsmr[0]
        else:
            gram=(weighted.T@weighted).toarray()
            theta=np.linalg.lstsq(gram,weighted.T@rhs,rcond=1e-13)[0]
        residual=design@theta-target
        updated=(1+(residual/scale)**2)**(-.25)
        if previous is not None and np.max(abs(design@(theta-previous)))<1e-8:
            converged=True;break
        weights,previous=updated,theta
    diagnostics=dict(irls_iterations=iteration+1,solver="sparse LSMR reference" if solver=="lsmr" else "small Gram SVD; rcond1e-13",
        converged_prediction_tolerance=converged,soft_l1_scale=float(scale),
        soft_l1_objective=float(np.sum(2*scale**2*(np.sqrt(1+(residual/scale)**2)-1))),
        rms_component_px=float(np.sqrt(np.mean(residual**2))),mae_component_px=float(np.mean(abs(residual))))
    if last_lsmr is not None:
        diagnostics.update(lsmr_istop=int(last_lsmr[1]),lsmr_iterations=int(last_lsmr[2]),lsmr_condition_estimate=float(last_lsmr[6]))
    return theta,diagnostics


def fast_robust_linear(design,target,scale=.3,max_irls=15):
    """Explicit E39-compatible opt-in to the Gram backend."""
    return robust_linear(design,target,scale,max_irls,solver="gram")


def lsmr_robust_linear(design,target,scale=.3,max_irls=15):
    """Original sparse backend exposed with the bridge's callable signature."""
    return robust_linear(design,target,scale,max_irls,solver="lsmr")
