import os

LLM_CONFIG = {
    "endpoints": [
        {
            "api_key": os.getenv("DIFFRAG_LLM_API_KEY", ""),
            "api_base_url": os.getenv("DIFFRAG_LLM_BASE_URL", "https://api.openai.com/v1"),
            "candidate_models": [os.getenv("DIFFRAG_LLM_MODEL", "qwen3-next-80b-a3b-instruct")],
            "max_attempts": 4,
        }
    ]
}

