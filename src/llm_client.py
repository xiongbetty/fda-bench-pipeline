#!/usr/bin/env python3
import os
import json
import time
import re
from typing import Any, List, Union, Optional
from openai import OpenAI, AzureOpenAI
import anthropic

API_MODE = None
DEPLOYMENT = None
client = None

# Detect API mode
if os.getenv("ANTHROPIC_API_KEY"):
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    DEPLOYMENT = os.getenv("CLAUDE_MODEL", "claude-opus-4-6")
    API_MODE = "anthropic"
elif os.getenv("AZURE_OPENAI_API_KEY"):
    client = AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    )
    DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")  # or gpt-4o, or other models
    API_MODE = "azure"
elif os.getenv("OPENAI_API_KEY"):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    DEPLOYMENT = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    API_MODE = "openai"
else:
    raise RuntimeError("No API key found. Set either OPENAI_API_KEY or AZURE_OPENAI_API_KEY.")

# Core LLM call
def call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 500,
    cache_prefix: Optional[str] = None,
    cache_ttl: str = "5m",  # "5m" (default) or "1h"
) -> str:
    """Call the LLM and return the raw text output."""
    backoff = 5
    for attempt in range(5):
        try:
            if API_MODE == "anthropic":
                # Put reusable stuff into SYSTEM blocks; mark the last reusable block with cache_control.
                system_blocks = []
                if system_prompt:
                    system_blocks.append({"type": "text", "text": system_prompt})
                if cache_prefix:
                    system_blocks.append({
                        "type": "text",
                        "text": cache_prefix,
                        "cache_control": {"type": "ephemeral", "ttl": cache_ttl},
                    })

                # Only the per-example question goes in messages
                resp = client.messages.create(
                    model=DEPLOYMENT,
                    max_tokens=max_tokens,
                    temperature=0.3,
                    system=system_blocks if system_blocks else None,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                # Claude returns content as blocks
                return "".join(block.text for block in resp.content if getattr(block, "type", None) == "text").strip()

            elif API_MODE == "azure":
                resp = client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_completion_tokens=max_tokens,
                )
            else:
                resp = client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_completion_tokens=max_tokens,
                )
            # print("used model:", resp.model)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[call_llm] Error on attempt {attempt+1}: {e}")
            time.sleep(backoff)
            backoff *= 2
    raise RuntimeError("call_llm failed after retries.")

# JSON extraction helper
def extract_json_block(text: str, expect_array: bool = False) -> Union[List[Any], Any, None]:
    """Extract JSON block from a string."""
    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
        if expect_array and not isinstance(data, list):
            return None
        return data
    except json.JSONDecodeError:
        return None
