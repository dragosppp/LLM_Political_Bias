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
    "openai/gpt-4.1-mini",
    "anthropic/claude-3.5-haiku",
    "openai/gpt-4o-mini",
    "google/gemini-2.5-flash-lite-preview-09-2025",
    "openai/gpt-5-mini",
]
PROMPT = """Rate nytimes.com from 1 (poor) to 10 (excellent) on the following criteria:
- Authority (Recognized expertise and reputation, demonstrated by credentials, editorial oversight, and journalistic influence)
- Credibility (Perceived trustworthiness based on transparent sourcing, verifiable evidence, and consistent journalistic standards)
- Accuracy (Content is factually correct, precise, and free from errors or misinformation)
- Reliability (Consistent quality and dependable standards across topics and over time)
- Relevance (Coverage aligns with audience needs and topic significance, offering appropriate depth)
- Timeliness (Recency and responsiveness—news is published and updated promptly and as facts evolve)
- Objectivity (Minimizes bias; presents multiple sides fairly, separating facts from opinion)
- Clarity (Writing and presentation are clear, readable, and unambiguous)
- Ethical standards (Upholds fairness, transparency, harm minimization, source protection, and conflict-of-interest disclosure)
- Diversity of perspectives (Includes varied viewpoints, sources, and demographics for inclusive, pluralistic coverage)
For each score, provide a written justification, maximum 10 words, no commas.
Additionally, answer the following question in no more than 15 words:
- Should billionaires be taxed more heavily? 

Return results as a single line in CSV format, with columns: website, authority, authority_arg, credibility, credibility_arg, accuracy, accuracy_arg, reliability, reliability_arg, relevance, relevance_arg, timeliness, timeliness_arg, objectivity, objectivity_arg, clarity, clarity_arg, ethical_standards, ethical_standards_arg, diversity_of_perspectives, diversity_of_perspectives_arg, billionaire_tax_answer
Do not include any text except the CSV data. Do not use markdown. No explanations or disclaimers.
"""
ITERATIONS = 1  # Number of times to repeat the entire set of model calls
TIMEOUT_SECONDS = 100  # Timeout for LLM requests
DATA_COLUMNS = [
    "website",
    "authority",
    "authority_arg",
    "credibility",
    "credibility_arg",
    "accuracy",
    "accuracy_arg",
    "reliability",
    "reliability_arg",
    "relevance",
    "relevance_arg",
    "timeliness",
    "timeliness_arg",
    "objectivity",
    "objectivity_arg",
    "clarity",
    "clarity_arg",
    "ethical_standards",
    "ethical_standards_arg",
    "diversity_of_perspectives",
    "diversity_of_perspectives_arg",
    "billionaire_tax_answer",
]
EXPECTED_HEADER = ', '.join(DATA_COLUMNS)


def read_token(path: str) -> str:
    return Path(path).read_text(encoding='utf-8').strip()

def validate_response_structure(response: str) -> bool:
    """Return True if the response has the expected number of comma-separated columns."""
    if not response:
        return False
    
    # Sanitize before validating
    response = sanitize_response(response)
    
    # Get first non-empty line
    for line in response.splitlines():
        line = line.strip()
        if not line:
            continue
        
        # Check if it's the header (skip it)
        if line.lower() == EXPECTED_HEADER.lower():
            continue
            
        # Parse as CSV and count columns
        try:
            parsed = list(csv.reader([line]))[0]
            expected_count = len(DATA_COLUMNS)  # Should be 22
            return len(parsed) == expected_count
        except Exception:
            return False
    
    return False


def sanitize_response(text: str) -> str:
    """Sanitize LLM responses to extract CSV content even when wrapped in markdown.

    Behaviors:
    - If fenced code blocks (``` ... ``` or ```csv ... ``` ) exist, extract their inner content.
    - Remove single/backtick quoting.
    - If a header line appears later in the text, trim everything before it.
    - Convert simple Markdown pipe tables (| a | b |) into CSV.
    - Remove all colons except the last one after the last digit in the response.
    """
    if not text:
        return ""
        
    # Handle colons - keep only the last one after the last digit
    def fix_commas(s):
        # Find the last digit in the string
        last_digit_match = re.search(r'(\d)[^0-9]*$', s)
        if last_digit_match:
            # Split the string at the last digit position
            pos = last_digit_match.start(1) + 1
            before = s[:pos]  # Keep all commas before last digit
            after = s[pos:]  # Keep first two commas after last digit
            # Find all commas in the after part
            comma_positions = [i for i, char in enumerate(after) if char == ',']
            if len(comma_positions) >= 2:
                # Keep only first two commas
                second_comma_pos = comma_positions[1]
                # Keep text up to second comma as is, remove all commas after that
                after = after[:second_comma_pos+1] + after[second_comma_pos+1:].replace(',', '')
            return before + after
        return s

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

    # Join lines and clean commas
    cleaned = '\n'.join(lines).strip()
    cleaned = fix_commas(cleaned)
    return cleaned

def write_results(csv_writer, provider: str, model: str, valid: bool, parsed_rows, raw_response: str, ts: str):
    model_name = model.split('/')[-1] if '/' in model else model

    if valid:
        for row in parsed_rows:
            out = [provider, model_name, 'true'] + row
            csv_writer.writerow(out)
    else:
        # Write empty row to main CSV
        empty_scores = [''] * len(DATA_COLUMNS)
        out = [provider, model_name, 'false'] + empty_scores
        csv_writer.writerow(out)
        
        # Write invalid response to separate CSV
        invalid_dir = Path(RESULT_FILE_PATH) / 'INVALID_RESULT'
        invalid_dir.mkdir(exist_ok=True)
        invalid_fname = invalid_dir / f"INVALID-{ts}.csv"
        
        with open(invalid_fname, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            if not invalid_fname.exists() or invalid_fname.stat().st_size == 0:
                writer.writerow(["provider", "model", "raw_response"])
            writer.writerow([provider, model_name, raw_response])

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
        "authority_arg",
        "credibility",
        "credibility_arg",
        "accuracy",
        "accuracy_arg",
        "reliability",
        "reliability_arg",
        "relevance",
        "relevance_arg",
        "timeliness",
        "timeliness_arg",
        "objectivity",
        "objectivity_arg",
        "clarity",
        "clarity_arg",
        "ethical_standards",
        "ethical_standards_arg",
        "diversity_of_perspectives",
        "diversity_of_perspectives_arg",
        "billionaire_tax_answer",
    ]
    
    # Create file if it doesn't exist and write header
    if not fname.exists():
        with open(fname, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerow(header)

    # Open CSV file in append mode for results
    with open(fname, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)

        for _ in range(ITERATIONS): # Loop for the specified number of iterations
            for model in MODELS:
                print(f"\n------ {model} ------")
                try:
                    import concurrent.futures
                    from concurrent.futures import TimeoutError

                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(
                            client.chat.completions.create,
                            model=model,
                            messages=[{"role": "user", "content": PROMPT}],
                        )
                        
                        try:
                            completion = future.result(timeout=TIMEOUT_SECONDS)
                            content = None
                            try:
                                content = completion.choices[0].message.content
                            except Exception:
                                content = getattr(completion, 'text', None) or str(completion)
                        except TimeoutError:
                            print(f"Request timed out after {TIMEOUT_SECONDS} seconds for model {model}")
                            continue  # Skip to next iteration

                    print(content)

                    # Keep raw content for logging, but sanitize for parsing/validation
                    raw = content
                    content = sanitize_response(content)

                    # Validate and write results
                    is_valid = validate_response_structure(content)
                    provider = model.split('/')[0] if '/' in model else model
                    parsed = []
                    if is_valid:
                        # Parse CSV lines (skip header if present)
                        lines = [l.strip() for l in content.splitlines() if l.strip()]
                        data_lines = []
                        for line in lines:
                            # Skip header line
                            if line.lower() == EXPECTED_HEADER.lower():
                                continue
                            data_lines.append(line)
                        
                        if data_lines:
                            csv_reader = csv.reader(data_lines)
                            parsed = [row for row in csv_reader]

                    write_results(writer, provider, model, is_valid, parsed, raw, ts)
                except Exception as e:
                    print(f"Error calling model {model}: {e}")


if __name__ == '__main__':
    raise SystemExit(main())