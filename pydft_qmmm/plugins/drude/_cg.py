"""SciPy 1.18 CG with a per-Drude displacement limit.

Adapted from scipy.optimize._optimize._minimize_cg.
"""
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.optimize._optimize import _LineSearchError, _line_search_wolfe12, _prepare_scalar_function


def minimize_cg(fun, x0, *, jac, gtol, maxiter, max_step, **kwargs):
    """SciPy custom minimizer for the analytic Drude objective."""
    objective = _prepare_scalar_function(fun, x0, jac=jac)
    f = objective.fun
    myfprime = objective.grad
    old_fval = f(x0)
    gfk = myfprime(x0)

    k = 0
    xk = x0
    # Sets the initial step guess to dx ~ 1
    old_old_fval = old_fval + np.linalg.norm(gfk) / 2

    warnflag = 0
    pk = -gfk
    gnorm = np.linalg.norm(gfk, ord=np.inf)

    sigma_3 = 0.01

    while (gnorm > gtol) and (k < maxiter):
        deltak = np.dot(gfk, gfk)

        cached_step = [None]

        def polak_ribiere_powell_step(alpha, gfkp1=None):
            xkp1 = xk + alpha * pk
            if gfkp1 is None:
                gfkp1 = myfprime(xkp1)
            yk = gfkp1 - gfk
            beta_k = max(0, np.dot(yk, gfkp1) / deltak)
            pkp1 = -gfkp1 + beta_k * pk
            gnorm = np.linalg.norm(gfkp1, ord=np.inf)
            return (alpha, xkp1, pkp1, gfkp1, gnorm)

        def descent_condition(alpha, xkp1, fp1, gfkp1):
            # Polak-Ribiere+ needs an explicit check of a sufficient
            # descent condition, which is not guaranteed by strong Wolfe.
            #
            # See Gilbert & Nocedal, "Global convergence properties of
            # conjugate gradient methods for optimization",
            # SIAM J. Optimization 2, 21 (1992).
            cached_step[:] = polak_ribiere_powell_step(alpha, gfkp1)
            alpha, xk, pk, gfk, gnorm = cached_step

            # Accept step if it leads to convergence.
            if gnorm <= gtol:
                return True

            # Accept step if sufficient descent condition applies.
            return np.dot(pk, gfk) <= -sigma_3 * np.dot(gfk, gfk)

        # alpha * pk moves all Drudes together. Bound the longest 3D step.
        longest = np.hypot.reduce(pk.reshape(-1, 3), axis=1).max()
        if not np.isfinite(longest) or longest == 0:
            warnflag = 2
            break
        amax = max_step / longest
        try:
            alpha_k, _, _, old_fval, old_old_fval, gfkp1 = _line_search_wolfe12(
                f, myfprime, xk, pk, gfk, old_fval, old_old_fval,
                c1=1e-4, c2=0.4, amin=min(1e-100, amax), amax=amax,
                extra_condition=descent_condition,
            )
        except _LineSearchError:
            # A short cap can preclude Wolfe curvature even on a quadratic.
            # Accept the endpoint if it gives sufficient decrease and still
            # slopes downhill too steeply for Wolfe. Restart CG at that point.
            endpoint = xk + amax * pk
            value = f(endpoint)
            slope = np.dot(gfk, pk)
            if not (np.isfinite(value) and value < old_fval
                    and value <= old_fval + 1e-4 * amax * slope):
                warnflag = 2
                break
            gradient = myfprime(endpoint)
            if not np.dot(gradient, pk) < 0.4 * slope:
                warnflag = 2
                break
            old_old_fval, old_fval = old_fval, value
            xk, gfk = endpoint, gradient
            pk = -gfk
            gnorm = np.linalg.norm(gfk, ord=np.inf)
            k += 1
            continue

        # Reuse already computed results if possible
        if alpha_k == cached_step[0]:
            alpha_k, xk, pk, gfk, gnorm = cached_step
        else:
            alpha_k, xk, pk, gfk, gnorm = polak_ribiere_powell_step(alpha_k, gfkp1)

        k += 1

    if not np.isfinite(old_fval) or not np.all(np.isfinite(gfk)):
        warnflag = 3
    elif gnorm > gtol and k >= maxiter:
        warnflag = 1
    messages = ("Converged", "Iteration limit reached", "Wolfe line search failed",
                "Nonfinite energy or gradient")
    return OptimizeResult(
        x=xk, fun=old_fval, jac=gfk, nit=k, status=warnflag,
        nfev=objective.nfev, njev=objective.ngev,
        success=warnflag == 0, message=messages[warnflag],
    )
