from pydantic import BaseModel, Field


class SolverConfig(BaseModel):
    """
    The parameters that can actually be changed by the LLM. Just the 
    time step and number of grid points.
    """
    nx: int = Field(gt=2)
    nt: float = Field(gt=2)


class Solution(BaseModel):
    """
    The PDE solution. It contains a list of (equidistant) grid points, timestamps and the
    solution `u(x_i, t_j)`. 
    """
    x: list[float]
    t: list[float]
    u: list[list[float]]

    nx: int
    nt: int
    dx: float
    dt: float

    alpha: float
    cfl: float
    
    runtime_seconds: float


class Evaluation(BaseModel):
    """
    Evaluation of numerical PDE solution. For now it just contains the max. absolute error
    over the space x time grid, as well as the cfl number and the total runtime.
    """
    max_error: float | None = None
    cfl: float
    runtime_seconds: float

