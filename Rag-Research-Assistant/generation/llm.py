"""
LLM wrapper with two interchangeable backends, chosen by config.LLM_PROVIDER:
  - "gemini": Gemini API via the google-genai SDK (needs GEMINI_API_KEY)
  - "ollama": fully local model via a running Ollama server
Everything else in the project only calls chat(system_prompt, user_prompt).
"""
from __future__ import annotations

import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

_gemini_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Create a key at "
                "https://aistudio.google.com/app/apikey and export it."
            )
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _chat_gemini(system_prompt: str, user_prompt: str, temperature: float) -> str:
    from google.genai import types

    client = _get_gemini_client()
    last_error = None
    for attempt in range(config.GEMINI_MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            return response.text or ""
        except Exception as e:  # free tier returns 429s when RPM/RPD is exceeded
            last_error = e
            time.sleep(2 ** attempt * 2)  # 2s, 4s, 8s, 16s
    raise RuntimeError(f"Gemini call failed after retries: {last_error}")


def _chat_ollama(system_prompt: str, user_prompt: str, temperature: float) -> str:
    import ollama

    response = ollama.chat(
        model=config.OLLAMA_LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
    )
    return response["message"]["content"]


def chat(system_prompt: str, user_prompt: str, temperature: float = None) -> str:
    temperature = config.OLLAMA_TEMPERATURE if temperature is None else temperature
    if config.LLM_PROVIDER == "gemini":
        return _chat_gemini(system_prompt, user_prompt, temperature)
    return _chat_ollama(system_prompt, user_prompt, temperature)
