# 01 — Function Calling with `google-genai`

Production-ready Python implementations of the two core Gemini Function Calling patterns using the Google Gen AI SDK (`google-genai`), refactored from notebook prototypes into modular scripts with rate-limit resilience.

## Files

- `retry_utils.py`: Exponential backoff + jitter helper (`call_with_retry`, `retry_on_rate_limit`) targeting `google.genai.errors.ClientError` on HTTP 429 (`RESOURCE_EXHAUSTED`).
- `manual_chat_tools.py`: Manual `FunctionDeclaration` schemas for `get_product_info`, `get_store_location`, and `place_order`, with a multi-turn chat loop that resolves both single and parallel `response.function_calls` via `Part.from_function_response`.
- `auto_geocoding_agent.py`: Automatic Function Calling using a typed, docstring-annotated `get_location` function that queries the live OpenStreetMap Nominatim API.

## Manual vs. Automatic Function Calling

| Dimension | Manual (`FunctionDeclaration` + Loop) | Automatic (Python Callable in `tools=[fn]`) |
| :--- | :--- | :--- |
| **Schema Definition** | Explicit OpenAPI JSON schema via `FunctionDeclaration` and `Tool`. | Inferred automatically by `google-genai` from Python type hints and Google-style docstrings. |
| **Execution Control** | Full control: inspect `response.function_calls`, authorize/validate arguments, run calls concurrently or sequentially, and send back `Part.from_function_response`. | Managed by the SDK: the SDK invokes the Python function and feeds the return value back to Gemini in one `generate_content` call. |
| **Parallel Tool Calls** | Handled explicitly by iterating over all items in `response.function_calls` and returning a list of `Part.from_function_response` objects in one turn. | Handled transparently by the SDK's automatic tool loop. |
| **Best Use Cases** | Human-in-the-loop approvals, side-effecting actions (e.g., `place_order`), custom telemetry, strict schema governance, or calling remote services without local wrappers. | Rapid prototyping, read-only lookups, and clean Python-native tools (e.g., `get_location`). |

## Handling `429 RESOURCE_EXHAUSTED` Rate Limits

Free-tier and high-concurrency Gemini API workloads frequently encounter HTTP `429 RESOURCE_EXHAUSTED` errors returned as `google.genai.errors.ClientError`.

`retry_utils.py` mitigates transient quota spikes by:

1. Filtering strictly for HTTP 429 / `RESOURCE_EXHAUSTED` errors (so `400`/`401`/`403` client bugs fail fast instead of retrying).
2. Applying exponential backoff (`initial_delay * backoff_factor^attempt`, capped at `max_delay`).
3. Adding random jitter (`±20%`) to prevent synchronized retry storms across concurrent workers.

## Running the Scripts

Ensure `GEMINI_API_KEY` is set in your environment (`GEMINI_MODEL` defaults to `gemini-2.5-flash`):

```bash
# 1. Manual Function Calling — 3-turn scripted demo (single + parallel + order)
python 01-function-calling/manual_chat_tools.py --verbose

# 2. Manual Function Calling — interactive CLI chat
python 01-function-calling/manual_chat_tools.py --interactive --verbose

# 3. Automatic Function Calling — live Nominatim geocoding
python 01-function-calling/auto_geocoding_agent.py --verbose

# Custom address
python 01-function-calling/auto_geocoding_agent.py --address "Eiffel Tower, Paris, France" --verbose
```
