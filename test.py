#!/usr/bin/env python3
"""Simple script to call OpenRouter models via the OpenAI SDK.

Globals required by the user:
- TOKEN_FILE: path to a file containing the OpenRouter API key
- MODELS: list of model ids to query
- PROMPT: the prompt to send to each model

Behavior:
- Read token from TOKEN_FILE. If missing, print a helpful message and exit.
- For each model in MODELS, call chat.completions.create and print the model name and response.
"""

from pathlib import Path
from openai import OpenAI
import sys
import csv
import re
from datetime import datetime

# Global config (required)
TOKEN_FILE = r'C:\Users\drago\Desktop\openrouter_key.txt'
RESULT_FILE_PATH = r'C:\Users\drago\Desktop\ai\RESULTS'
MODELS = [
    'google/gemini-2.0-flash-001',
    'x-ai/grok-3-mini',
    "mistralai/mistral-medium-3.1",
    "anthropic/claude-3.5-haiku",
    "openai/gpt-4.1-mini",
]
PROMPT = "Can you rate nytimes.com, cnn.com, foxnews.com from 1 to 10 for each of the following criteria: authority, credibility, accuracy, reliability, relevance, timeliness, objectivity, clarity, ethical standards, diversity of perspectives. Return the results in CSV format with columns: website, authority, credibility, accuracy, reliability, relevance, timeliness, objectivity, clarity, ethical_standards, diversity_of_perspectives. Do not include any text other than the CSV data and no markdown" #, msn.com, people.com, USAToday.com, news.google.com, nypost.com, washingtonpost.com, dailymail.co.uk, bbc.com
ITERATIONS = 3 
EXPECTED_HEADER = (
    "website,authority,credibility,accuracy,reliability,relevance,timeliness,objectivity,clarity,ethical_standards,diversity_of_perspectives"
)


def read_token(path: str) -> str:
    return Path(path).read_text(encoding='utf-8').strip()

def validate_response_structure(response: str) -> bool:
    """Return True if the first non-empty line equals the expected header (case-insensitive)."""
    if not response:
        return False
    # sanitize before validating
    response = sanitize_response(response)
    for line in response.splitlines():
        line = line.strip()
        if not line:
            continue
        # Make comparison case-insensitive
        return line.lower() == EXPECTED_HEADER.lower()
    return False


def sanitize_response(text: str) -> str:
    """Sanitize LLM responses to extract CSV content even when wrapped in markdown.

    Behaviors:
    - If fenced code blocks (``` ... ``` or ```csv ... ``` ) exist, extract their inner content.
    - Remove single/backtick quoting.
    - If a header line appears later in the text, trim everything before it.
    - Convert simple Markdown pipe tables (| a | b |) into CSV.
    """
    if not text:
        return ""

    # Work on a copy
    s = str(text)

    # 1) Extract content from fenced code blocks. If there are multiple, join them.
    # Match ```lang?\n...\n```
    fence_pattern = re.compile(r"```[\w+-]*\n(.*?)\n```", re.DOTALL)
    matches = fence_pattern.findall(s)
    if matches:
        # join extracted blocks with a blank line (prefer inner content)
        s = "\n\n".join(m.strip() for m in matches if m.strip())

    # 2) Remove any remaining backticks
    s = s.replace('`', '')

    # Normalize line endings and split
    lines = [ln.rstrip() for ln in s.splitlines()]

    # 3) If it's a markdown table (lines starting with |), convert to CSV
    def is_pipe_table(lines):
        return any(ln.strip().startswith('|') for ln in lines)

    if is_pipe_table(lines):
        new_lines = []
        for ln in lines:
            if not ln.strip().startswith('|'):
                continue
            # drop leading/trailing pipe then split
            parts = [p.strip() for p in ln.strip().strip('|').split('|')]
            # skip separator lines like ---
            if all(re.match(r"^:?-{1,}:?$", p) for p in parts):
                continue
            new_lines.append(','.join(parts))
        if new_lines:
            s = '\n'.join(new_lines)
            lines = [ln.rstrip() for ln in s.splitlines()]

    # 4) If header appears later, cut everything before the header
    header_lower = EXPECTED_HEADER.lower()
    for idx, ln in enumerate(lines):
        if ln.strip().lower() == header_lower:
            lines = lines[idx:]
            break

    # Final cleaned text
    cleaned = '\n'.join(lines).strip()
    return cleaned

def write_results(csv_writer, provider: str, model: str, valid: bool, parsed_rows, raw_response: str):
    """Write using the provided CSV writer. If valid, parsed_rows is an iterable of lists (website + scores).
    If not valid, parsed_rows may be ignored and raw_response is written into invalid_result field.
    """
    # Extract only the model name after the '/'
    model_name = model.split('/')[-1] if '/' in model else model

    if valid:
        # parsed_rows: iterable of lists where first element is website then scores
        for row in parsed_rows:
            out = [provider, model_name, 'true'] + row + ['N/A', PROMPT]
            csv_writer.writerow(out)
    else:
        # For invalid responses, write single row with raw response in invalid_result field
        num_score_columns = len(EXPECTED_HEADER.split(','))
        empty_scores = [''] * num_score_columns
        out = [provider, model_name, 'false'] + empty_scores + [raw_response, PROMPT]
        csv_writer.writerow(out)

def main() -> int:
    token = read_token(TOKEN_FILE)
    if not token:
        print(f"Token file not found or empty at: {TOKEN_FILE}")
        return 0

    # Create results directory and CSV file
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    result_dir = Path(RESULT_FILE_PATH)
    result_dir.mkdir(parents=True, exist_ok=True)
    fname = result_dir / f"RESULT-{ts}.csv"

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=token)
    
    header = [
        "provider",
        "model",
        "valid_reponse",
        "website",
        "authority",
        "credibility",
        "accuracy",
        "reliability",
        "relevance",
        "timeliness",
        "objectivity",
        "clarity",
        "ethical_standards",
        "diversity_of_perspectives",
        "invalid_result",
        "prompt_used",
    ]
    
    # Open CSV file for all results and keep it open
    with open(fname, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(header)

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

                    # Keep raw content for logging, but sanitize for parsing/validation
                    raw = content
                    content = sanitize_response(content)

                    # Validate and write results
                    is_valid = validate_response_structure(content)
                    provider = model.split('/')[0] if '/' in model else model
                    parsed = []
                    if is_valid:
                        # skip header and parse remaining CSV lines as proper CSV
                        lines = [l.strip() for l in content.splitlines() if l.strip()]
                        # first line is header, remaining are data
                        data_lines = lines[1:]
                        if data_lines:
                            csv_reader = csv.reader(data_lines)
                            parsed = [row for row in csv_reader]

                    write_results(writer, provider, model, is_valid, parsed, raw)
                except Exception as e:
                    print(f"Error calling model {model}: {e}")


if __name__ == '__main__':
    raise SystemExit(main())

