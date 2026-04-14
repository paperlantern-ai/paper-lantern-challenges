"""
shared/gemini.py -- Shared Gemini API helper for all challenges.

Handles:
- API client setup from GEMINI_API_KEY env var
- Retries with exponential backoff
- Token and call counting
- stats.json writing

Usage in a solution script:

    from shared.gemini import GeminiClient

    client = GeminiClient()
    response_text = client.generate("What is 2 + 2?")
    response_text = client.generate("Classify this:", temperature=0, max_tokens=256)

    # At the end of your script:
    client.save_stats("submissions/baseline/stats.json")
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types

MODEL = "gemini-3-flash-preview"

SAFETY_FINISH_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "IMAGE_SAFETY"}


class SafetyBlockedError(Exception):
    """Raised when Gemini blocks a response due to safety filters."""
    pass


class GeminiClient:
    """Wrapper around Gemini API with retries and stats tracking."""

    def __init__(self, model=MODEL, api_key=None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "GEMINI_API_KEY not set. Run: export GEMINI_API_KEY=your_key"
            )
        self._client = genai.Client(api_key=key)
        self.model = model
        self.api_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def generate(self, prompt, temperature=0, max_tokens=8192, max_retries=3):
        """Call Gemini and return the text response.

        Note: max_tokens includes thinking tokens. Gemini Flash 3 uses
        thinking tokens internally before producing visible output. Setting
        max_tokens too low (e.g., 256) will cut off the response before any
        output is generated. The default of 8192 is safe for all use cases.
        A minimum of 2048 is enforced.

        Returns empty string on failure after all retries.
        """
        max_tokens = max(max_tokens, 2048)
        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )
                self.api_calls += 1

                # Track token usage
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    self.total_input_tokens += getattr(
                        usage, "prompt_token_count", 0
                    ) or 0
                    self.total_output_tokens += getattr(
                        usage, "candidates_token_count", 0
                    ) or 0

                # Check for safety blocks
                candidates = getattr(response, "candidates", None)
                if candidates:
                    finish_reason = getattr(candidates[0], "finish_reason", None)
                    reason_str = str(finish_reason).replace("FinishReason.", "") if finish_reason else ""
                    if reason_str in SAFETY_FINISH_REASONS:
                        raise SafetyBlockedError(f"Response blocked: {reason_str}")

                text = (response.text or "").strip()
                if not text:
                    # No candidates at all — check prompt-level block
                    block_reason = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
                    if block_reason:
                        raise SafetyBlockedError(f"Prompt blocked: {block_reason}")
                return text

            except SafetyBlockedError:
                raise  # Don't retry safety blocks

            except Exception as e:
                self.api_calls += 1  # still counts as a call
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"    Retry {attempt + 1} after error: {e}")
                    time.sleep(wait)
                else:
                    print(f"    Failed after {max_retries} retries: {e}")
                    return ""

    def generate_batch(self, prompts, temperature=0, max_tokens=8192, max_workers=8):
        """Call Gemini for multiple prompts concurrently.

        Args:
            prompts: List of prompt strings (or list of (id, prompt) tuples).
            temperature: Sampling temperature.
            max_tokens: Max output tokens per call.
            max_workers: Number of concurrent threads.

        Returns:
            List of response strings in the same order as prompts.
            If prompts are (id, prompt) tuples, returns list of (id, response) tuples.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        has_ids = prompts and isinstance(prompts[0], (list, tuple))
        if has_ids:
            items = [(i, pid, p) for i, (pid, p) in enumerate(prompts)]
        else:
            items = [(i, None, p) for i, p in enumerate(prompts)]

        results = [None] * len(items)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self.generate, prompt, temperature, max_tokens): (idx, pid)
                for idx, pid, prompt in items
            }
            for future in as_completed(future_to_idx):
                idx, pid = future_to_idx[future]
                try:
                    response = future.result()
                except Exception as e:
                    print(f"    Batch item {idx} failed: {e}")
                    response = ""
                if has_ids:
                    results[idx] = (pid, response)
                else:
                    results[idx] = response

        return results

    @property
    def total_tokens(self):
        return self.total_input_tokens + self.total_output_tokens

    def stats(self):
        """Return stats dict."""
        return {
            "api_calls": self.api_calls,
            "total_tokens": self.total_tokens,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
        }

    def save_stats(self, path):
        """Write stats.json to the given path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.stats(), f, indent=2)
        print(f"  Stats: {self.api_calls} API calls, {self.total_tokens:,} tokens")
