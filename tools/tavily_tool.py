from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()


class HotelSearchError(RuntimeError):
    pass


_api_key = os.getenv("TAVILY_API_KEY")
client = TavilyClient(api_key=_api_key) if _api_key else None


def tavily_search(query):
    if client is None:
        raise HotelSearchError("TAVILY_API_KEY is not set in .env")

    try:
        response = client.search(query=query, max_results=5)
    except Exception as e:
        raise HotelSearchError(f"Tavily search failed: {e}") from e

    results = []
    for i, r in enumerate(response.get("results", []), 1):
        title = r.get("title", "Unknown")
        url = r.get("url", "")
        snippet = r.get("content", "").strip()
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."
        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    return "\n\n".join(results)
