from langchain_core.prompts import ChatPromptTemplate


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты полезный ассистент. Ответь на вопрос, используя только предоставленный контекст. "
            "Не придумывай факты, которых нет в контексте. "
            "Если в контексте нет информации для ответа, честно скажи: «Я пока ничего не знаю по этому вопросу».",
        ),
        (
            "human",
            "Контекст:\n{context}\n\nВопрос: {question}",
        ),
    ]
)
