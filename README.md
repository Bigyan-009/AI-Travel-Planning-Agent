# AI Travel Planning System

A multi-agent travel planner built with LangGraph. Give it a natural-language travel request and it returns a complete trip plan — flights, hotels, and a day-by-day itinerary.

## How it works

```
START ─┬─► flight_agent ──┐
       └─► hotel_agent  ──┴─► itinerary_agent ─► END
```

- **Flight Agent** — extracts origin/destination from your query (LLM structured output) and searches AviationStack for live flights.
- **Hotel Agent** — searches the web via Tavily for hotel recommendations.
- **Itinerary Agent** — combines both and produces the final user-facing plan.

Flight and hotel agents run in **parallel**. Itinerary tokens **stream live** into the UI.

## Tech Stack

LangGraph · LangChain · Groq (LLaMA 3.3 70B) · PostgreSQL · Streamlit · Tavily · AviationStack

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up PostgreSQL

Install PostgreSQL, then create the database:

```sql
CREATE DATABASE langgraph_memory_demo;
```

### 4. Create a `.env` file

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
DATABASE_URL=postgresql://postgres:your_password@localhost:5432/langgraph_memory_demo
```

Get free API keys from [Groq](https://console.groq.com), [Tavily](https://tavily.com), and [AviationStack](https://aviationstack.com).

## Run

**Web app:**
```bash
streamlit run frontend.py
```

**CLI:**
```bash
python main.py
```

## Example prompt

> Plan a complete 7-day Japan trip including flights, hotels and sightseeing under ₹2 lakhs.

Plans are auto-saved as markdown to `travel_plans/` and can be downloaded from the UI.
