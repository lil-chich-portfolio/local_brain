from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Вопрос пользователя")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Вопрос не может быть пустым")
        return v


class ChatResponse(BaseModel):
    answer: str


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks: int


class ErrorResponse(BaseModel):
    detail: str
