from typing import Protocol

from poisson_agent.agent.models import LLMResponse, Message, ToolDefinition

class LLMProvider(Protocol):

    async def generate( self, messages: list[Message], tools: list[ToolDefinition] ) -> LLMResponse:
        ...

