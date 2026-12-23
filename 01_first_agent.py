from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool

load_dotenv()

@tool
def word_count(text: str) -> int:
    """Count the number of words in a piece of text."""
    return len(text.split())

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
agent = create_agent(
    model=llm,
    tools=[word_count],
    system_prompt="You are a helpful assistant. Use tools when they help.",
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "How many words are in 'LangChain makes agents easy to build'?"}]
})
print(result["messages"][-1].content)