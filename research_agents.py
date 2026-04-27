import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tavily import TavilyClient

load_dotenv()



def _get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)



@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic.
    Returns titles, URLs and snippets."""
    try:
        tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = tavily.search(query=query, max_results=5)
        out = []
        for r in results["results"]:
            out.append(
                f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
            )
        return "\n----\n".join(out)
    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"



REACT_PROMPT = PromptTemplate.from_template("""You are a helpful research assistant.

You have access to the following tools:
{tools}

Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")



def build_search_agent():
    llm = _get_llm()
    agent = create_react_agent(llm, [web_search], REACT_PROMPT)
    return AgentExecutor(agent=agent, tools=[web_search], verbose=False, handle_parsing_errors=True)


def build_reader_agent():
    llm = _get_llm()
    agent = create_react_agent(llm, [scrape_url], REACT_PROMPT)
    return AgentExecutor(agent=agent, tools=[scrape_url], verbose=False, handle_parsing_errors=True)



_writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports. "
        "Tailor your tone, complexity, and vocabulary specifically for this target audience: {audience}.",
    ),
    (
        "human",
        """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.""",
    ),
])

writer_chain = _writer_prompt | _get_llm() | StrOutputParser()



_critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    (
        "human",
        """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...""",
    ),
])

critic_chain = _critic_prompt | _get_llm() | StrOutputParser()



_chat_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful research assistant. Answer the user's questions based purely on "
        "the following research report context. If the answer is not in the report, say so.\n\n"
        "Research Report Context:\n{report}",
    ),
    ("human", "{question}"),
])

chat_chain = _chat_prompt | _get_llm() | StrOutputParser()



def run_research_pipeline(topic: str, audience: str = "General Public") -> dict:
    state = {}

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "input": f"Find recent, reliable and detailed information about: {topic}"
    })
    state["search_results"] = search_result.get("output", "")

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "input": (
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:800]}"
        )
    })
    state["scraped_content"] = reader_result.get("output", "")

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )
    state["report"] = writer_chain.invoke({
        "topic": topic,
        "audience": audience,
        "research": research_combined,
    })

    state["feedback"] = critic_chain.invoke({"report": state["report"]})
    return state


if __name__ == "__main__":
    topic = input("Enter a research topic: ")
    result = run_research_pipeline(topic)
    print("\n=== REPORT ===\n", result["report"])
    print("\n=== FEEDBACK ===\n", result["feedback"])