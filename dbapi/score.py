import os
import json
import requests
from dotenv import load_dotenv
from utils import danger_scores

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL = "gemini-2.5-flash"
GENERATE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

prompt = lambda events, lat, long, time: f"""
You are a safety analyst.

Task:
- Evaluate the safety of the location at latitude {lat} and longitude {long} at {time}.
- Provide a **danger score** from 1 (very safe) to 5 (very dangerous).
- List **key reasons** for this score based on nearby events.
- Consider the **recency** of the crimes commited in the past

Nearby Events (2025, within 100 meters):
{events}

Output Format (JSON):
{{
    "danger_score": <integer 1-5>,
    "reasons": [
        "<reason 1>",
        "<reason 2>",
        "...",
    ],
}}
Respond ONLY in this JSON format. Do not include explanations outside the JSON.
"""

danger_score_prompt = lambda event, description : f"""
You are a safety analyst.

Task:
- Evaluate the safety of the event at {event} given {description}

Examples of danger classification:
 {danger_scores}

Output Format (JSON):
{{
    "danger_score": <integer 1-5>
}}
Respond ONLY in this JSON format. Do not include explanations outside the JSON.
"""


def _ask_gemini(text):
    response = requests.post(
        GENERATE_URL,
        params={"key": API_KEY},
        json={
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        },
        timeout=30,
    )
    response.raise_for_status()
    content = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(content)


def generate(events, lat, long, time):
    try:
        content = _ask_gemini(prompt(events, lat, long, time))
        content['events'] = events
        return content
    except Exception as e:
        raise e


def score_single(event, description):
    try:
        return _ask_gemini(danger_score_prompt(event, description))
    except Exception as e:
        raise e
