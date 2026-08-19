import fastmcp
from poisson_agent.agent.models import Message, ToolDefinition
from poisson_agent.agent.providers.base import LLMProvider
from poisson_agent.parser import extract_evaluation, extract_action


async def run_agent( provider: LLMProvider, 
                     mcp_client: fastmcp.Client, 
                     messages: list[Message], 
                     max_iterations: int = 20):

    # List all available tools
    mcp_tools = await mcp_client.list_tools()
    tools = [
        ToolDefinition(
            name=tool.name,
            description=tool.description or "",
            input_schema=tool.inputSchema,
        )
        for tool in mcp_tools
    ]

    # Print a nice convergence table
    pending_action = ""
    pending_config = None
    experiment = 0
    print(
        f"{'Iter':>4} | "
        f"{'nx':>5} | "
        f"{'nt':>8} | "
        f"{'CFL':>7} | "
        f"{'Error':>11} | "
        f"{'Runtime':>9} | "
        f"Action"
    )

    print("-" * 90)

    # Iterate for a max number of steps. Interesting numerics!
    while experiment < max_iterations:

        # Ask the LLM what to do
        response = await provider.generate( messages=messages, tools=tools )

        # Are we done?
        if not response.tool_calls:
            if response.text is None:
                raise RuntimeError( "The LLM did not return text or tool calls." )

            return response.text

        # Record the request for tool calls
        messages.append( 
            Message(
                role="assistant",
                content={
                    "text": response.text,
                    "tool_calls": [
                        call.model_dump()
                        for call in response.tool_calls
                    ]
                }
            )
        )

        # Execute the requested tool calls
        for call in response.tool_calls:

            result = await mcp_client.call_tool( call.name, call.arguments )

            if call.name == "solve_pde":
                pending_action = extract_action( response.text )
                pending_config = call.arguments["config"]
            elif call.name == "evaluate_solution":
                experiment += 1
                evaluation = extract_evaluation(result)

                print(
                    f"{experiment:4d} | "
                    f"{pending_config['nx']:5d} | "
                    f"{pending_config['nt']:8d} | "
                    f"{evaluation.cfl:7.3f} | "
                    f"{evaluation.max_error:11.3e} | "
                    f"{evaluation.runtime_seconds:8.3f}s | "
                    f"{pending_action}"
                )

            # Add tool result to the context
            messages.append( Message(
                role="tool",
                tool_call_id=call.id,
                content=result,
            ))

        # Loop back to `provider.generate()`

    raise RuntimeError( f"Agent exceeded {max_iterations} iterations.")