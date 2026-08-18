from anthropic import AsyncAnthropic

from poisson_agent.agent.models import Message, ToolCall, LLMResponse, ToolDefinition

class AnthropicProvider:
    def __init__( self, model: str="claude-sonnet-5", max_tokens: int=2048 ):
        self.client = AsyncAnthropic( )
        self.model = model
        self.max_tokens = max_tokens

    def _convert_tools( self, tools: list[ToolDefinition] ) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema
            }
            for tool in tools
        ]

    def _convert_messages( self, messages: list[Message] ) -> tuple[str, list[dict]]:
        system_parts = []
        claude_messages = []
        for message in messages:
            if message.role == "system":
                system_parts.append(str(message.content))
            elif message.role == "user":
                claude_messages.append( {
                    "role": "user",
                    "content": str(message.content)
                })

            # Assistant response
            elif message.role == "assistant":
                blocks = []
                content = message.content
                if isinstance( content, dict ):
                    text = content.get( "text" )
                    if text:
                        blocks.append( {
                            "type": "text",
                            "text": text,
                        })
                    for call in content.get( "tool_calls", [] ):
                        blocks.append( {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["name"],
                            "input": call["arguments"]
                        })
                else:
                    # Just plain text
                    blocks.append({
                        "type": "text",
                        "text": str(content)
                    })

                claude_messages.append({
                    "role": "assistant",
                    "content": blocks,
                })

            # Tool result
            elif message.role == "tool":
                claude_messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.tool_call_id,
                            "content": str(message.content),
                        }
                    ],
                })

            # Unknown type
            else:
                raise ValueError( f"Unsupported message role: {message.role}" )

        system_message = "\n\n".join( system_parts )
        return system_message, claude_messages

    async def generate( self, messages: list[Message], 
                              tools: list[ToolDefinition],
                      ) -> LLMResponse:
        # Put everything in a format that Anthropic knows.
        system, claude_messages = self._convert_messages( messages )
        claude_tools = self._convert_tools( tools )

        # Let the LLM work
        response = await self.client.messages.create( 
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=claude_messages,
            tools=claude_tools
        )

        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append( block.text )
            elif block.type == "tool_use":
                tool_calls.append( ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input
                ) )

        return LLMResponse( text="\n".join(text_parts), tool_calls=tool_calls )