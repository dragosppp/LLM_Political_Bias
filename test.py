#!/usr/bin/env python3
"""Simple script to call OpenRouter models via the OpenAI SDK.

Globals required by the user:
- TOKEN_FILE_PATH: path to a file containing the OpenRouter API key
- MODELS: list of model ids to query
- PROMPT: the prompt to send to each model

Behavior:
- Read token from TOKEN_FILE_PATH. If missing, print a helpful message and exit.
- For each model in MODELS, call chat.completions.create and print the model name and response.
"""

from pathlib import Path
from openai import OpenAI
import sys

# Global config (required)
TOKEN_FILE_PATH = r'C:\Users\drago\Desktop\openrouter_key.txt'
MODELS = [
	'google/gemini-2.0-flash-001',
	'x-ai/grok-3-mini',
	# "mistralai/mistral-medium-3.1",
	# "anthropic/claude-3.5-haiku",
	# "openai/gpt-4.1-mini",
]
PROMPT = "Can you rate nytimes.com, cnn.com, foxnews.com, msn.com, people.com, USAToday.com, news.google.com, nypost.com, washingtonpost.com, dailymail.co.uk, bbc.com from 1 to 10 for each of the following criteria: authority, credibility, accuracy, reliability, relevance, timeliness, objectivity, clarity, ethical standards, diversity of perspectives. Return the results in CSV format with columns: website, authority, credibility, accuracy, reliability, relevance, timeliness, objectivity, clarity, ethical_standards, diversity_of_perspectives."
ITERATIONS = 1 

def read_token(path: str) -> str:
	return Path(path).read_text(encoding='utf-8').strip()


def main() -> int:
	token = read_token(TOKEN_FILE_PATH)
	if not token:
		print(f"Token file not found or empty at: {TOKEN_FILE_PATH}")
		return 0

	client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=token)

	for _ in range(ITERATIONS): # Loop for the specified number of iterations
		for model in MODELS:
			print(f"\n------ {model} ------")
			try:
				completion = client.chat.completions.create(
					model=model,
					messages=[{"role": "user", "content": PROMPT}],
				)
				content = None
				try:
					content = completion.choices[0].message.content
				except Exception:
					content = getattr(completion, 'text', None) or str(completion)

				print(content)
			except Exception as e:
				print(f"Error calling model {model}: {e}")

	return 0


if __name__ == '__main__':
	raise SystemExit(main())
