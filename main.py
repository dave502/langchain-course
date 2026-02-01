
from typing import List
from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by agent"""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answers and sources"""
    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="The list of sources used to generate the answer")

'''"
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches the web for a given query.
    Args:
        query: The query to search for.
    Returns:
        The search results.
    """
    # Simulate a web search
    # print(f"Searching the web for: {query}")
    return tavily.search(query=query)
'''

llm = ChatOpenAI(model="gpt-5")
tools = [TavilySearch()] #[search]
#agent = create_agent(model=llm, tools=tools)
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    # print("Hello from langchain-course!")
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in Paris now?")})
    print(f"Agent response: {result}")


if __name__ == "__main__":
    main()
