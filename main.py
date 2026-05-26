"""
LangGraph Multi-Agent Travel Booking System with Long-Term Memory.

Pipeline:

    START ─┬─► flight_agent ──┐
           └─► hotel_agent  ──┴─► itinerary_agent ─► END

flight_agent and hotel_agent run in parallel. itinerary_agent waits for both
before producing the final user-facing plan.

Setup:
  pip install -r requirements.txt

.env example:
  DATABASE_URL=postgresql://postgres:your_password@localhost:5432/langgraph_memory
  GROQ_API_KEY=your_groq_api_key
  TAVILY_API_KEY=your_tavily_api_key
  AVIATIONSTACK_API_KEY=your_aviationstack_api_key
"""

import os
import operator
from typing import TypedDict, Annotated, Optional

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights


load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing. Please add it to your .env file.")


llm = ChatGroq(model="llama-3.3-70b-versatile")


# ── Structured extraction for flight params ─────────────────────────────────
class FlightQuery(BaseModel):
    """Flight search parameters extracted from a free-text travel request."""

    origin_iata: Optional[str] = Field(
        None,
        description="3-letter IATA code for the departure airport (e.g. DEL, BOM, JFK). "
                    "Infer from the city or country if possible. Null if not stated.",
    )
    dest_iata: Optional[str] = Field(
        None,
        description="3-letter IATA code for the arrival airport. "
                    "Infer from destination city/country (Japan → NRT, France → CDG, UAE → DXB). "
                    "Null only if no destination can be inferred at all.",
    )
    departure_date: Optional[str] = Field(
        None,
        description="Departure date in YYYY-MM-DD format if mentioned, else null.",
    )


def extract_flight_params(query: str) -> FlightQuery:
    structured_llm = llm.with_structured_output(FlightQuery)
    try:
        return structured_llm.invoke(
            [
                SystemMessage(
                    content="Extract flight search parameters from the user's travel request. "
                            "Infer IATA codes from city or country names. Return null fields "
                            "only when the information is truly absent."
                ),
                HumanMessage(content=query),
            ]
        )
    except Exception:
        return FlightQuery()


# ── State ───────────────────────────────────────────────────────────────────
class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    errors: Annotated[list[str], operator.add]
    llm_calls: Annotated[int, operator.add]


# ── Agents ──────────────────────────────────────────────────────────────────
def flight_agent(state: TravelState):
    params = extract_flight_params(state["user_query"])

    if not params.dest_iata and not params.origin_iata:
        return {
            "flight_results": "No specific origin or destination could be inferred from the request. "
                              "Please include a city or country.",
            "messages": [AIMessage(content="Flight agent: no route inferred")],
            "llm_calls": 1,
            "errors": [],
        }

    try:
        flight_data = search_flights(
            dep_iata=params.origin_iata,
            arr_iata=params.dest_iata,
        )
        if not flight_data.strip():
            flight_data = (
                f"No live flights currently found for "
                f"{params.origin_iata or '?'} → {params.dest_iata or '?'}. "
                "AviationStack's free tier only returns flights operating right now; "
                "the itinerary will plan around typical routes."
            )
            errors = []
        else:
            header = f"_Searched route: {params.origin_iata or '?'} → {params.dest_iata or '?'}_\n\n"
            flight_data = header + flight_data
            errors = []
    except Exception as e:
        flight_data = f"⚠️ Flight search failed: {e}"
        errors = [f"flight_agent: {e}"]

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content=f"Flight results for {params.origin_iata or '?'}→{params.dest_iata or '?'}"
            )
        ],
        "llm_calls": 1,  # the structured-output extraction call
        "errors": errors,
    }


def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = tavily_search(query)
        if not hotel_results.strip():
            hotel_results = "No hotel results returned by web search."
        errors = []
    except Exception as e:
        hotel_results = f"⚠️ Hotel search failed: {e}"
        errors = [f"hotel_agent: {e}"]

    return {
        "hotel_results": hotel_results,
        "messages": [AIMessage(content="Hotel information fetched")],
        "llm_calls": 0,  # tavily is a web search, not an LLM call
        "errors": errors,
    }


def itinerary_agent(state: TravelState):
    """Produce the final user-facing travel plan.

    Replaces the previous itinerary + final agent pair — both called the LLM
    on the same state with overlapping prompts.
    """
    error_note = ""
    if state.get("errors"):
        joined = "; ".join(state["errors"])
        error_note = (
            f"\n\n⚠️ Some data sources returned errors: {joined}. "
            "Work with whatever data is available and clearly flag any gaps to the user."
        )

    prompt = f"""
Produce a complete, polished, user-ready travel plan in markdown.

User Query:
{state['user_query']}

Flight Results:
{state['flight_results']}

Hotel Results:
{state['hotel_results']}
{error_note}

The response should include:
- ## Trip Overview (1–2 sentences)
- ## Flights — recommend the best fit from the results above
- ## Hotels — pick 2–3 from the results above and justify
- ## Day-by-Day Itinerary
- ## Budget Summary — if the user mentioned a budget, validate the plan against it

Write directly for the end user. Do not mention agents, tools, or internal state.
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are an expert travel planner producing user-ready itineraries."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": 1,
    }


# ── Graph ───────────────────────────────────────────────────────────────────
graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)

# Parallel fan-out: both agents start from START and converge at the itinerary.
graph.add_edge(START, "flight_agent")
graph.add_edge(START, "hotel_agent")
graph.add_edge("flight_agent", "itinerary_agent")
graph.add_edge("hotel_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", END)


# ── Checkpointer with connection pool ───────────────────────────────────────
# autocommit=True is required: PostgresSaver.setup() runs `CREATE INDEX CONCURRENTLY`
# which cannot execute inside a transaction block.
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    max_size=10,
    kwargs={"autocommit": True, "row_factory": dict_row},
)

checkpointer = PostgresSaver(pool)
checkpointer.setup()

app = graph.compile(checkpointer=checkpointer)


# ── CLI ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "user_aarohi"}}

    user_input = input("Enter travel request: ")

    result = app.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "errors": [],
            "llm_calls": 0,
        },
        config=config,
    )

    print("\nFINAL RESPONSE:\n")
    print(result["itinerary"])
    if result.get("errors"):
        print("\n⚠️ Issues encountered:")
        for err in result["errors"]:
            print(f"  - {err}")
