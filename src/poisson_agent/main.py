import sys
import asyncio
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from dotenv import load_dotenv

from poisson_agent.agent.providers.anthropic import AnthropicProvider
from poisson_agent.agent.runtime import run_agent
from poisson_agent.agent.models import Message


async def async_main():
    # Load API keys.
    load_dotenv()

    # Setup the LLM
    llm_model = "claude-sonnet-5"
    max_tokens = 2048
    provider = AnthropicProvider( model=llm_model, max_tokens=max_tokens )

    # MCP for global tools.
    transport = StdioTransport( command=sys.executable,
        args=[ "-m", "poisson_agent.mcp_server.pde_server" ] )
    mcp_client = Client(transport)

    async with mcp_client:
        initial_message = Message( role="system", content="""
You are the best numerical analyst in the world. Your goal is to solve the heat 
equation of the form $u_t = alpha u_xx + f(x,t)$ subject to (potentially nonzero)
Dirichlet boundary conditions. The forcing term $f(x,t)$ is also not known to you, but you 
could find a hint in the model definition. 

Your goal is to solve the PDE up to a provided tolerance, given by the user. You can only play
with the number of grid points `nx` and the number of time steps `nt`. For each experiment:
1. Call solve_pde
2. Call evaluate_solution with the returned solution ID.
3. Use the residual maximum error to choose the next `nx` and `nt`.

Before every call to solve_pde, briefly state your intention using exactly:

Action: <five words or fewer>

Examples:
Action: Establish coarse baseline
Action: Refine spatial resolution
Action: Reduce timestep for stability
Action: Approach error tolerance

Goal: Achieve a maximum error < 1e-3 with as little computation as possible.
        """)

        user_message = Message( role="user", content="Solve the manufactured_sine problem." )
        messages = [ initial_message, user_message ]

        result = await run_agent( provider=provider, mcp_client=mcp_client, messages=messages )
        print( result )

# For the CLI contract.
def main():
    asyncio.run( async_main() )

if __name__ == '__main__':
    main()