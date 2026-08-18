import sys
import numpy as np
from poisson_agent.numerical.models import PDEModel
from poisson_agent.numerical.setup import Solution, Evaluation

def evaluateErrorNorm( problem: PDEModel, solution: Solution ):
    u = np.asarray( solution.u )
    x = np.asarray( solution.x )
    t = solution.t

    exact = 0.0 * u
    for n, tn in enumerate(t):
        exact[n,:] = problem.exact_solution( x, tn )

    # Compute all errors
    error = u - exact
    if not np.all(np.isfinite(error)):
        max_error = sys.float_info.max # pydantic and json do not like "inf" or NaN
    else:
        max_error = float(np.max(np.abs(error)))

    return Evaluation( max_error=max_error, 
                       cfl=solution.cfl, 
                       runtime_seconds=solution.runtime_seconds )