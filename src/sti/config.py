import os

from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
CHEAP_MODEL = os.getenv("CHEAP_MODEL", "")
STRONG_MODEL = os.getenv("STRONG_MODEL", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
