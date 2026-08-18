from pydantic import BaseModel, Field

class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict


class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: dict


class LLMResponse(BaseModel):
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class Message(BaseModel):
    role: str
    content: object
    tool_call_id: str|None = None