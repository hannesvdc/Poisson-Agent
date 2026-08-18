import time
import numpy as np

from poisson_agent.numerical.models import PDEModel
from poisson_agent.numerical.setup import SolverConfig, Solution

def solvePDE( problem: PDEModel, config: SolverConfig ) -> Solution:
    start = time.perf_counter()

    # Define the finite-differences grid
    nx = int( config.nx )
    nt = int( config.nt )
    x = np.linspace( problem.x_min, problem.x_max, nx )
    t = np.linspace( 0.0, problem.t_final, nt+1 )
    dx = (x[-1] - x[0]) / (nx - 1)
    dt = (t[-1] - t[0]) / nt
    alpha = problem.alpha
    cfl = alpha * dt / dx**2 

    # Solution with initial and boundary conditions.
    u = np.zeros( (nt+1, nx) )
    u[0,:] = problem.initial_condition( x )
    u[0,0] = problem.left_boundary( 0.0 )
    u[0,-1] = problem.right_boundary( 0.0 )

    # Time stepping
    for n in range(nt):
        tn = t[n]

        # FD
        u_xx = (np.roll(u[n,:],1) - 2.0*u[n,:] + np.roll(u[n,:],-1)) / dx**2
        f = problem.forcing( x, tn )
        u_new = u[n,:] + dt * ( alpha * u_xx + f )

        # Boundary conditions
        u[n+1,:] = u_new
        u[n+1,0] = problem.left_boundary( t[n+1] )
        u[n+1,-1] = problem.right_boundary( t[n+1] )

    runtime = time.perf_counter() - start
    return Solution( x=x.tolist(), t=t.tolist(), u=u.tolist(), nx=nx, nt=nt, dx=dx, dt=dt, alpha=alpha, cfl=cfl, runtime_seconds=runtime )