from agents import Agent, ModelSettings,OpenAIChatCompletionsModel
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI

load_dotenv(override=True)
google_api_key = os.getenv('GOOGLE_API_KEY')
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
gemini_client = AsyncOpenAI(base_url=GEMINI_BASE_URL, api_key=google_api_key)
gemini_model = OpenAIChatCompletionsModel(model="gemini-3.1-flash-lite", openai_client=gemini_client)
model = gemini_model

INSTRUCTIONS = """
You are a research assistant. Given a search term, you search the web for that term and 
produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 words.
Capture the main points and be succinct. Reply only with the summary.
"""
from agents import Agent, function_tool , set_tracing_disabled
from ddgs import DDGS


@function_tool
def web_search(query: str, max_results: int = 5) -> str:
  """Search the web using DuckDuckGo and return titles, URLs, and snippets."""
  with DDGS() as ddgs:
    results = list(ddgs.text(query, max_results=max_results))
  if not results:
    return "No results found."
  formatted = []
  for r in results:
    formatted.append(
        f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet:"
        f" {r.get('body')}"
    )
  return "\n\n".join(formatted)
set_tracing_disabled(True)

settings = ModelSettings(tool_choice="auto")
tools = [web_search]

search_agent = Agent(name="Search Agent", instructions=INSTRUCTIONS, tools=tools, model=model, model_settings=settings)