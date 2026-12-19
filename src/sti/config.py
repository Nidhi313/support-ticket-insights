import os

from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
CHEAP_MODEL = os.getenv("CHEAP_MODEL", "")
STRONG_MODEL = os.getenv("STRONG_MODEL", "")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "") or "low"
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "") or "v3"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
