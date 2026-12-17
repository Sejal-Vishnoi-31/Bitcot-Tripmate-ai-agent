# TripMate

## 1. Project Overview

TripMate is a Python CLI travel assistant built for a technical assessment at Bitcot Technologies. It answers travel questions for four cities—Tokyo, Bangkok, Barcelona, and Reykjavik—using local destination guides, a mock weather dataset, and Google Gemini function calling.

## 2. Features

- **Destination guide search (`search_destination_guide`)**: Searches local text guides (visa info, best time to visit, local customs, packing tips, and safety) using embeddings and cosine similarity.
- **Weather lookup (`get_weather_forecast`)**: Reads monthly weather estimates from a local JSON file (`data/weather/mock_weather.json`).
- **Multi-tool usage**: Lets the Gemini model call both tools together when needed (for example, combining weather and packing tips).
- **Handles unsupported requests**: Politely refuses requests like flight or hotel booking without making up fake details.
- **Validation and logging**: Validates inputs, handles errors cleanly, and writes JSONL logs to `logs/tripmate.jsonl` without logging API keys.

## 3. Technologies Used

- Python 3.10+ (tested on Python 3.12.10)
- `google-genai` (official Google Gen AI Python SDK for Gemini function calling)
- `sentence-transformers` (`all-MiniLM-L6-v2` embeddings)
- `numpy` (cosine similarity search)
- `python-dotenv` (environment variables)
- `pytest` (unit and integration tests)

## 4. Project Structure

```text
tripmate-agent/
├── main.py                        # Terminal CLI entry point
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # Project and pytest configuration
├── .env.example                   # Sample environment variables
├── data/
│   ├── destinations/              # tokyo.txt, bangkok.txt, barcelona.txt, reykjavik.txt
│   └── weather/mock_weather.json  # Mock 12-month weather data
├── tripmate/
│   ├── config.py                  # Loads .env settings and paths
│   ├── agent.py                   # Gemini tool-calling loop (run_agent)
│   ├── rag/                       # loader.py and vector_store.py
│   ├── tools/                     # guide_tool.py and weather_tool.py
│   └── utils/                     # validators.py, exceptions.py, logger.py
└── tests/
    ├── unit/                      # Unit tests for tools, RAG, utils, and agent
    └── integration/               # End-to-end multi-tool flow test
```

## 5. Setup and Run (Windows PowerShell)

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Set up your `.env` file:
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and add your `GEMINI_API_KEY`.

4. Run the CLI app:
   ```powershell
   python main.py
   ```

5. Run the test suite:
   ```powershell
   python -m pytest
   ```
   All 71 unit and integration tests run offline (using mocked Gemini and embedding models) and pass (`71 passed`).

## 6. How It Works

When you enter a question in `main.py`, `run_agent()` validates the input and sends your query along with the schemas for `search_destination_guide` and `get_weather_forecast` to Gemini (`client.models.generate_content`). The model decides on its own whether to call one tool, both tools, or answer directly without tools. After executing any requested tools, TripMate sends the function responses back to Gemini so it can write the final reply. Every decision, tool call, result, and error is logged to `logs/tripmate.jsonl`.

```mermaid
flowchart TD
    User["User"] --> CLI["CLI (main.py)"]
    CLI --> Agent["Agent (tripmate/agent.py)"]
    Agent --> LLM["Google Gemini LLM"]
    LLM --> Decision{"Dynamic Tool Selection"}

    Decision -->|"Direct answer / refuse booking"| Agent
    Decision -->|"search_destination_guide"| RAG["Destination Files -> Loader & Chunks -> Sentence Transformers -> NumPy Search"]
    Decision -->|"get_weather_forecast"| Weather["mock_weather.json -> Weather Lookup -> Structured Result"]

    RAG --> Agent
    Weather --> Agent
    Agent -->|"Function responses"| LLM
    Agent -->|"Final answer"| CLI
    CLI --> User

    Agent -.->|"Logs & errors"| Logger["JSONL Logger (logs/tripmate.jsonl)"]
```

## 7. Example Queries

- **Destination guide only**: `"What should I know before visiting Tokyo?"` -> Calls `search_destination_guide` and explains local customs.
- **Weather only**: `"What is the weather in Barcelona in May?"` -> Calls `get_weather_forecast` and returns seasonal conditions and temperature range.
- **Multi-tool packing advice**: `"What should I pack for Reykjavik in January?"` -> Calls both `get_weather_forecast` and `search_destination_guide` to combine winter temperatures with packing tips.
- **Unsupported request**: `"Book my flight to Bangkok."` -> Calls no tools and explains that TripMate cannot book flights, hotels, or tickets.

## 8. Limitations

- **Mock weather data**: Weather responses come from static monthly estimates in `data/weather/mock_weather.json`, not live weather forecasts.
- **API key required for live runs**: Running `main.py` requires a valid `GEMINI_API_KEY` in `.env` and internet access for the Gemini API (and first-time `all-MiniLM-L6-v2` download if not cached).
- **Four destinations only**: Only Tokyo, Bangkok, Barcelona, and Reykjavik are currently included.
- **Single-turn queries**: `main.py` handles each question independently without remembering previous turns.
