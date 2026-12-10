"""Automatic Function Calling geocoding agent using Google Gen AI SDK.

Demonstrates passing a typed, documented Python function directly to
``GenerateContentConfig(tools=[...])`` so the SDK automatically derives the
OpenAPI schema, executes the live OpenStreetMap Nominatim API call, and feeds
the result back to Gemini.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any

import requests
from google import genai
from google.genai.types import GenerateContentConfig

from retry_utils import call_with_retry

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_USER_AGENT = os.getenv(
    "NOMINATIM_USER_AGENT",
    "gemini-adk-labs/0.1 (function-calling-geocoding-demo)",
)


def get_location(
    amenity: str | None = None,
    street: str | None = None,
    city: str | None = None,
    county: str | None = None,
    state: str | None = None,
    country: str | None = None,
    postalcode: str | None = None,
) -> list[dict[str, Any]]:
    """Get latitude and longitude coordinates for a structured address.

    Queries the OpenStreetMap Nominatim search API using whichever structured
    address components are provided.

    Args:
        amenity: Name or type of amenity or point of interest.
        street: Street name and optional house number.
        city: City or town name.
        county: County name.
        state: State or province name.
        country: Country name.
        postalcode: Postal or ZIP code.

    Returns:
        A list of matching location dictionaries containing ``display_name``,
        ``lat``, ``lon``, ``class``, and ``type``. Returns an empty list if
        no match is found or the request fails.
    """
    raw_params: dict[str, str | None] = {
        "amenity": amenity,
        "street": street,
        "city": city,
        "county": county,
        "state": state,
        "country": country,
        "postalcode": postalcode,
        "format": "json",
        "limit": "3",
    }
    params = {k: v for k, v in raw_params.items() if v is not None}
    logger.info("Querying Nominatim API with params=%s", params)

    try:
        response = requests.get(
            NOMINATIM_URL,
            params=params,
            headers={"User-Agent": NOMINATIM_USER_AGENT},
            timeout=10,
        )
        response.raise_for_status()
        results: list[dict[str, Any]] = response.json()
    except requests.RequestException as exc:
        logger.error("Failed to fetch location data from Nominatim: %s", exc)
        return []

    return [
        {
            "display_name": item.get("display_name"),
            "lat": item.get("lat"),
            "lon": item.get("lon"),
            "class": item.get("class"),
            "type": item.get("type"),
        }
        for item in results
    ]


def geocode_prompt(
    client: genai.Client,
    prompt: str,
    model_id: str = MODEL_ID,
) -> str:
    """Resolve a natural language geocoding prompt using Automatic Function Calling."""
    response = call_with_retry(
        client.models.generate_content,
        model=model_id,
        contents=prompt,
        config=GenerateContentConfig(
            tools=[get_location],
            temperature=0,
        ),
    )
    return response.text or ""


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Automatic Function Calling geocoding demo using Nominatim."
    )
    parser.add_argument(
        "--address",
        default="1600 Amphitheatre Pkwy, Mountain View, CA 94043",
        help="Address to geocode when --prompt is not specified.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional full natural language prompt overriding --address.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Gemini model ID (default: {MODEL_ID}, or set GEMINI_MODEL).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable INFO-level logging for outgoing Nominatim calls.",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    if not os.getenv("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY environment variable is not set.")
        return 1

    prompt = (
        args.prompt
        if args.prompt
        else f"I want to get the coordinates for the following address:\n{args.address}"
    )

    client = genai.Client()
    result = geocode_prompt(client, prompt, model_id=args.model)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
