# gemini-adk-labs

Practice labs and engineering prototypes for the Gemini API (`google-genai`), Multimodal RAG, and ADK Agents.

## Modules

| Module | Topic | Description |
| :--- | :--- | :--- |
| [`01-prompt-design`](./01-prompt-design/) | Prompt Design | Notes and experiments on prompt engineering patterns for Gemini. |
| [`01-function-calling`](./01-function-calling/) | Function Calling | Manual `FunctionDeclaration` schemas with multi-turn parallel tool execution, Automatic Function Calling with Python type hints, and HTTP 429 retry handling. |

## Quick Start

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set your Gemini API key (and optional model override):

   ```bash
   # Windows (PowerShell)
   $env:GEMINI_API_KEY="your-api-key-here"
   # Optional: defaults to gemini-2.5-flash
   $env:GEMINI_MODEL="gemini-2.5-flash"
   ```

   ```bash
   # macOS / Linux
   export GEMINI_API_KEY="your-api-key-here"
   export GEMINI_MODEL="gemini-2.5-flash"
   ```

4. Run a module example (see each module's `README.md` for details).
