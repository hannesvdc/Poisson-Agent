from fastmcp import FastMCP
from uuid import uuid4

from poisson_agent.numerical.models import SineDecay, ManufacturedSine, GaussianDiffusion, PDEModel
from poisson_agent.numerical.setup import SolverConfig, Evaluation
from poisson_agent.numerical.solver import solvePDE
from poisson_agent.numerical.evaluator import evaluateErrorNorm

mcp = FastMCP( "PDE Solver" )
solutions = {}

def get_problem( name: str ) -> PDEModel:
    if name.lower() == "sine_decay":
        return SineDecay()
    elif name.lower() == "manufactured_sine":
        return ManufacturedSine()
    elif name.lower() == "gaussian_diffusion":
        return GaussianDiffusion()
    else:
        raise ValueError( f"Unknown PDE Problem {name}." )


@mcp.tool
def solve_pde( name: str, config: SolverConfig ) -> str:
    problem = get_problem( name )
    solution = solvePDE( problem, config )

    solution_id = str( uuid4() )
    solutions[solution_id] = {
        "problem": problem,
        "solution": solution,
    }

    return solution_id

@mcp.tool
def evaluate_solution( solution_id: str ) -> Evaluation:
    stored_solution = solutions[solution_id]
    return evaluateErrorNorm( stored_solution["problem"], stored_solution["solution"] )


# Start the server
if __name__ == '__main__':
    mcp.run()