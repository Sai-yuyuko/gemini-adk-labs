"""Manual Function Calling demo and interactive CLI using Google Gen AI SDK.

Demonstrates explicit ``FunctionDeclaration`` schemas, multi-turn chat sessions,
single and parallel ``response.function_calls`` execution loops, and returning
structured tool payloads via ``Part.from_function_response``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Callable

from google import genai
from google.genai.types import FunctionDeclaration, GenerateContentConfig, Part, Tool

from retry_utils import call_with_retry

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ---------------------------------------------------------------------------
# Manual Function Declarations (OpenAPI JSON Schema)
# ---------------------------------------------------------------------------

GET_PRODUCT_INFO_DECL = FunctionDeclaration(
    name="get_product_info",
    description="Get the stock status and SKU identifier for a given Google Store product.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "product_name": {
                "type": "STRING",
                "description": "The product name, e.g. 'Pixel 9' or 'Pixel 9 Pro XL'.",
            }
        },
        "required": ["product_name"],
    },
)

GET_STORE_LOCATION_DECL = FunctionDeclaration(
    name="get_store_location",
    description="Get the street address of the closest Google Store for a given location.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "location": {
                "type": "STRING",
                "description": "City, state, or region to search near, e.g. 'Mountain View, CA'.",
            }
        },
        "required": ["location"],
    },
)

PLACE_ORDER_DECL = FunctionDeclaration(
    name="place_order",
    description="Place an order for a product to be shipped to a customer's address.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "product": {
                "type": "STRING",
                "description": "Name of the product to order.",
            },
            "address": {
                "type": "STRING",
                "description": "Full shipping address.",
            },
        },
        "required": ["product", "address"],
    },
)

RETAIL_TOOL = Tool(
    function_declarations=[
        GET_PRODUCT_INFO_DECL,
        GET_STORE_LOCATION_DECL,
        PLACE_ORDER_DECL,
    ]
)

# ---------------------------------------------------------------------------
# Mock Backend Handlers
# ---------------------------------------------------------------------------

_MOCK_INVENTORY: dict[str, dict[str, Any]] = {
    "pixel 9": {"sku": "GA04834-US", "in_stock": "yes", "quantity": 42},
    "pixel 9 pro": {"sku": "GA05226-US", "in_stock": "yes", "quantity": 18},
    "pixel 9 pro xl": {"sku": "GA08475-US", "in_stock": "yes", "quantity": 11},
}

_MOCK_STORES: dict[str, str] = {
    "mountain view": "2000 N Shoreline Blvd, Mountain View, CA 94043, US",
    "new york": "76 9th Ave, New York, NY 10011, US",
    "chicago": "845 W Fulton Market, Chicago, IL 60607, US",
}

_ORDER_COUNTER = 12345


def handle_get_product_info(product_name: str) -> dict[str, Any]:
    """Simulate an inventory lookup API call."""
    normalized = product_name.strip().lower()
    if normalized in _MOCK_INVENTORY:
        return {"product": product_name, **_MOCK_INVENTORY[normalized]}
    return {
        "product": product_name,
        "sku": "UNKNOWN",
        "in_stock": "no",
        "quantity": 0,
    }


def handle_get_store_location(location: str) -> dict[str, Any]:
    """Simulate a store locator API call."""
    normalized = location.strip().lower()
    for city_key, address in _MOCK_STORES.items():
        if city_key in normalized:
            return {"query": location, "store": address}
    return {
        "query": location,
        "store": "2000 N Shoreline Blvd, Mountain View, CA 94043, US",
        "note": "Nearest flagship store returned as fallback.",
    }


def handle_place_order(product: str, address: str) -> dict[str, Any]:
    """Simulate an order placement API call."""
    global _ORDER_COUNTER
    order_number = _ORDER_COUNTER
    _ORDER_COUNTER += 1
    return {
        "product": product,
        "shipping_address": address,
        "payment_status": "paid",
        "order_number": order_number,
        "est_arrival": "2 days",
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_product_info": handle_get_product_info,
    "get_store_location": handle_get_store_location,
    "place_order": handle_place_order,
}


# ---------------------------------------------------------------------------
# Multi-turn Function Calling Loop
# ---------------------------------------------------------------------------


def execute_tool_calls(function_calls: list[Any]) -> list[Part]:
    """Execute one or more model-requested function calls and return response Parts."""
    response_parts: list[Part] = []

    for fn_call in function_calls:
        fn_name = fn_call.name
        fn_args = dict(fn_call.args) if fn_call.args else {}
        logger.info("Executing tool '%s' with args=%s", fn_name, fn_args)

        handler = TOOL_REGISTRY.get(fn_name)
        if handler is None:
            result: dict[str, Any] = {"error": f"Unknown tool: {fn_name}"}
            logger.error("Model requested unregistered tool: %s", fn_name)
        else:
            try:
                result = handler(**fn_args)
            except TypeError as exc:
                result = {"error": f"Invalid arguments for {fn_name}: {exc}"}
                logger.error("Argument mismatch for tool '%s': %s", fn_name, exc)

        logger.info("Tool '%s' returned: %s", fn_name, result)
        response_parts.append(
            Part.from_function_response(
                name=fn_name,
                response={"content": result},
            )
        )

    return response_parts


def run_chat_turn(chat: Any, user_message: str, max_tool_rounds: int = 5) -> str:
    """Send a user message and resolve all single or parallel tool-call rounds.

    Args:
        chat: An active ``client.chats`` session configured with ``RETAIL_TOOL``.
        user_message: The user's natural language prompt.
        max_tool_rounds: Safety cap on consecutive tool-call round trips.

    Returns:
        The model's final natural language response text.
    """
    response = call_with_retry(chat.send_message, user_message)

    rounds = 0
    while response.function_calls:
        rounds += 1
        if rounds > max_tool_rounds:
            raise RuntimeError(
                f"Exceeded maximum tool-calling rounds ({max_tool_rounds})."
            )

        logger.info(
            "Tool round %d: model requested %d function call(s).",
            rounds,
            len(response.function_calls),
        )
        tool_response_parts = execute_tool_calls(list(response.function_calls))
        response = call_with_retry(chat.send_message, tool_response_parts)

    return response.text or ""


def create_retail_chat(client: genai.Client, model_id: str = MODEL_ID) -> Any:
    """Initialize a multi-turn chat session with manual retail function declarations."""
    return client.chats.create(
        model=model_id,
        config=GenerateContentConfig(
            temperature=0,
            tools=[RETAIL_TOOL],
        ),
    )


def run_demo(chat: Any) -> None:
    """Run the 3-turn scripted demo covering single and parallel function calls."""
    demo_prompts = [
        "Do you have the Pixel 9 in stock?",
        (
            "What about the Pixel 9 Pro XL? Is there a store in Mountain View, CA "
            "that I can visit to try one out?"
        ),
        (
            "I'd like to order a Pixel 9 Pro XL and have it shipped to "
            "1155 Borregas Ave, Sunnyvale, CA 94089."
        ),
    ]

    for idx, prompt in enumerate(demo_prompts, start=1):
        print(f"\n--- Turn {idx} ---")
        print(f"User: {prompt}")
        reply = run_chat_turn(chat, prompt)
        print(f"Assistant: {reply}")


def run_interactive(chat: Any) -> None:
    """Run an interactive terminal chat loop."""
    print("Google Store Assistant (type 'exit' or 'quit' to stop)")
    while True:
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        reply = run_chat_turn(chat, user_input)
        print(f"Assistant: {reply}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Manual Function Calling demo with Google Gen AI SDK."
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive CLI chat session instead of running the 3-turn demo.",
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Gemini model ID (default: {MODEL_ID}, or set GEMINI_MODEL).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable INFO-level tool execution logging.",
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

    client = genai.Client()
    chat = create_retail_chat(client, model_id=args.model)

    if args.interactive:
        run_interactive(chat)
    else:
        run_demo(chat)

    return 0


if __name__ == "__main__":
    sys.exit(main())
