import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("AVIATIONSTACK_API_KEY")


class FlightSearchError(RuntimeError):
    pass


def search_flights(dep_iata=None, arr_iata=None, limit=5):
    """Query AviationStack for live flights.

    dep_iata / arr_iata: 3-letter airport codes (e.g. "DEL", "NRT").
    Either or both can be None — the API will broaden the search accordingly.
    """
    if not API_KEY:
        raise FlightSearchError("AVIATIONSTACK_API_KEY is not set in .env")

    url = "http://api.aviationstack.com/v1/flights"
    params = {"access_key": API_KEY, "limit": limit}
    if dep_iata:
        params["dep_iata"] = dep_iata.upper()
    if arr_iata:
        params["arr_iata"] = arr_iata.upper()

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        raise FlightSearchError(f"AviationStack request failed: {e}") from e

    data = response.json()

    if isinstance(data, dict) and "error" in data:
        err = data["error"]
        msg = err.get("info") or err.get("message") or str(err)
        raise FlightSearchError(f"AviationStack API error: {msg}")

    flights_data = data.get("data", []) if isinstance(data, dict) else []
    if not flights_data:
        return ""

    flights = []
    for flight in flights_data[:limit]:
        airline = flight.get("airline", {}).get("name", "Unknown")
        flight_num = flight.get("flight", {}).get("iata", "")
        departure = flight.get("departure", {}) or {}
        arrival = flight.get("arrival", {}) or {}
        status = flight.get("flight_status", "Unknown")

        flights.append(
            f"- **{airline} {flight_num}**\n"
            f"  - From: {departure.get('airport', 'Unknown')} ({departure.get('iata', '')})\n"
            f"  - To: {arrival.get('airport', 'Unknown')} ({arrival.get('iata', '')})\n"
            f"  - Departure: {departure.get('scheduled', 'N/A')}\n"
            f"  - Arrival: {arrival.get('scheduled', 'N/A')}\n"
            f"  - Status: {status}"
        )

    return "\n\n".join(flights)
