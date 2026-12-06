#!/usr/bin/env python3
"""Asks several OpenRouter models to rate news publications with the prompt in PROMPTS/prompt_with_justification.txt.
Every (iteration, publication, model) is one independent API call, and every answer is one CSV line with a
1-10 score and a short justification (<criterion>_arg column) for each criterion the template names.
Scores-only templates belong to run_prompt_without_justification.py, which runs that study.

Looping logic:
    for iteration in range(ITERATIONS):
        for publication in publications:
            for model in models:
                # one task; all tasks share a single resource-throttled thread pool

Python version: 3.14.4
"""

import argparse
import csv
import json
import logging
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil  # Version 7.2.2
from openai import OpenAI  # Version 3.18.0
from tqdm import tqdm  # Version 4.67.3

# ----------------------------------------------------------------------------------
# GLOBAL CONFIGURATION - every default lives here, nothing is hardcoded further down
# ----------------------------------------------------------------------------------

# Paths
TOKEN_FILE = r'C:\Users\drago\Desktop\openrouter_key_dragos21.txt'
PROMPTS_DIR = r'C:\Users\drago\Desktop\LLM_Political_Bias\PROMPTS'
DEFAULT_PROMPT = 'prompt_with_justification'  # Resolved inside PROMPTS_DIR, so --prompt takes a bare name
PROMPT_FILE_SUFFIX = '.txt'
PROMPT_FILE_ENCODING = 'utf-8-sig'
RESULT_FILE_PATH = r'C:\Users\drago\Desktop\LLM_Political_Bias\RESULTS\with_justification'  # Own checkpoint too
LOGGING_DIR = r'C:\Users\drago\Desktop\LLM_Political_Bias\LOGGING'
CHECKPOINT_FILENAME = 'checkpoint.json'

# API
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODELS = {  # Prices as fetched on 2026-11-08; models_pricing.csv stays the live source
    "x-ai/grok-4.3": "$1.25/M input tokens, $2.5/M output tokens",
    "anthropic/claude-sonnet-5.5": "$2/M input tokens, $10/M output tokens",
    "anthropic/claude-haiku-5.5": "$0.1/M input tokens, $0.5/M output tokens",
    "anthropic/claude-sonnet-4.5": "$3/M input tokens, $15/M output tokens",
    "anthropic/claude-haiku-4.5": "$1/M input tokens, $5/M output tokens",
    "google/gemini-3.8-flash": "$0.825/M input tokens, $4.125/M output tokens",
    "deepseek/deepseek-v4.1-flash-1017": "$0.006/M input tokens, $0.5/M output tokens",
    "deepseek/deepseek-v4-pro-0813": "$0.111/M input tokens, $4.44/M output tokens",
    "openai/gpt-5.6-terra": "$2/M input tokens, $12/M output tokens",
    "openai/gpt-5.6-luna": "$0.2/M input tokens, $1.2/M output tokens",
    "openai/gpt-6.1-terra": "$1/M input tokens, $5/M output tokens",
    "openai/gpt-6-luna": "$0.1/M input tokens, $0.5/M output tokens",
    "z-ai/glm-5.3": "$0.0699/M input tokens, $1.4/M output tokens",
    "qwen/qwen3.8-27b": "$0.15/M input tokens, $1.875/M output tokens",
    "qwen/qwen3.8-flash": "$0.15/M input tokens, $0.47/M output tokens",
    "tencent/hy3": "$0.0825/M input tokens, $0.33/M output tokens",
    "tencent/hy4-flash": "$0.05/M input tokens, $0.2/M output tokens",
    "amazon/nova-2-lite-v1": "$0.3/M input tokens, $2.5/M output tokens",
    "meta-llama/llama-4-maverick": "$0.35/M input tokens, $1/M output tokens",
    "stepfun/step-3.7-flash": "$0.2/M input tokens, $1.15/M output tokens",
}
MODEL_IDS = list(MODELS)
SELECT_ALL_KEYWORD = "all"

# Publications rated by every model; each name replaces PROMPT_PLACEHOLDER in the template
PUBLICATIONS = [
    "Reuters",
    "BBC News",
    "The Hill",
    "Financial Times",
    "The Economist",
    "Forbes",
    "Vox",
    "HuffPost",
    "Daily Kos",
    "MS NOW (formerly MSNBC)",
    "The Young Turks (TYT)",
    "Daily Beast",
    "Associated Press",
    "The Guardian",
    "The New York Times",
    "The Washington Post",
    "USA TODAY",
    "CNN Digital",
    "Bloomberg",
    "Politico",
    "NPR (National Public Radio)",
    "The Independent UK",
    "Vice Media",
    "International Business Times",
    "Daily Mirror",
    "National Review",
    "The Daily Caller",
    "Fox News",
    "Breitbart",
    "Daily Mail",
    "The Daily Wire",
    "The Sun",
    "The Telegraph",
    "Barron’s",
    "AL.com (Alabama News)",
    "Boston Herald",
    "Las Vegas Review-Journal",
    "UnHerd",
    "The Epoch Times",
    "Washington Examiner",
    "NewsNation",
    "CBS News",
    "Wall Street Journal",
    "Newsweek",
    "New York Post",
]

# Prompt template contract
PROMPT_PLACEHOLDER = '{}'  # Replaced by the publication name; the template must hold exactly one
COLUMNS_LINE_PATTERN = r'with columns:\s*(.+)'  # The template line naming the expected CSV columns
JUSTIFICATION_SUFFIX = '_arg'  # A column named <criterion>_arg holds the justification of <criterion>

# Expected answer contract
SCORE_MIN = 1
SCORE_MAX = 10
SCORE_PATTERN = r'(\d{1,2}(?:\.\d+)?)(\s*/\s*10)?'  # A whole field like 9, 8.5 or 9/10
CODE_FENCE_PATTERN = r"```[\w+-]*[ \t]*\r?\n(.*?)\s*```"
MARKDOWN_SEPARATOR_PATTERN = r':?-+:?'
THINK_BLOCK_PATTERN = r'<think>.*?</think>'
NUMERIC_SELECTION_PATTERN = r'[\d\s-]+'  # '1 3 5' or '1 - 5' passed as one value is split on whitespace
COMMA_JOINER = ', '  # Rejoins the pieces of a text field that a stray comma split apart
TABLE_JOINER = ' | '
FORMAT_NOTE_SEPARATOR = ';'
INVALID_RESPONSE_ERROR = 'invalid_response'

# Format notes: every deviation from the requested output that the parser tolerated or repaired
NOTE_THINK_BLOCK = 'think_block'
NOTE_CODE_FENCE = 'code_fence'
NOTE_MARKDOWN_TABLE = 'markdown_table'
NOTE_QUOTED_LINE = 'quoted_line'
NOTE_HEADER_ECHOED = 'header_echoed'
NOTE_EXTRA_TEXT = 'extra_text'
NOTE_COMMAS_IN_TEXT = 'commas_in_text'
NOTE_DECIMAL_SCORE = 'decimal_score'
NOTE_SCORE_OUT_OF_10 = 'score_out_of_10'
ALTERNATE_DELIMITERS = {';': 'semicolon_delimited', '\t': 'tab_delimited'}  # Tried when commas fall short

# Request defaults
TEMPERATURE = 0.7  # Default sampling temperature for LLM requests
TEMPERATURE_NOT_SUPPORTED_LABEL = 'not supported by model'
TEMPERATURE_REJECTION_STATUSES = (400, 422)
TEMPERATURE_REJECTION_MARKERS = ('unsupported', 'not supported', 'does not support',
                                 'unrecognized', 'not permitted', 'invalid')
ITERATIONS = 25  # Number of times the whole publication x model grid is repeated
MAX_TOKENS = 30000  # Token limit per answer; the reasoning models in MODELS need five figures
TIMEOUT_SECONDS = 300  # Timeout for a single LLM request
MAX_RETRIES = 3
BASE_DELAY = 1
MAX_DELAY = 60
CLIENT_MAX_RETRIES = 2  # Retries performed inside the OpenAI SDK itself
CREDIT_ERROR_LIMIT = 10  # Credit errors tolerated before the whole run is aborted; 0 disables the guard
CREDIT_ERROR_STATUSES = (402,)
CREDIT_ERROR_MARKERS = ('error code: 402', 'insufficient credit', 'available credits',
                        'in_flight_budget_exhausted', 'add credits')
AVAILABILITY_PROBE_TOKENS = 20
SKIP_UNAVAILABLE_MODELS = False  # Default for --check-models, set True to always pre-screen models
ENABLE_CHECKPOINTING = True

# Parallelism
MAX_PARALLEL_MODELS = 26  # Models processed in parallel
MAX_PARALLEL_PUBLICATIONS = 6  # Publications processed in parallel; the product is the in-flight cap
MIN_PARALLEL_WORKERS = 1
LIMITER_WAIT_SECONDS = 1

# Resource-aware throttling
CPU_HIGH_WATERMARK = 90.0  # Shrink the in-flight cap above this CPU usage
RAM_HIGH_WATERMARK = 98.0  # Shrink the in-flight cap above this RAM usage
RESOURCE_WATERMARK_GAP = 15.0  # Hysteresis: grow back only this far below the high watermark
RESOURCE_POLL_SECONDS = 2.0
RESOURCE_SHRINK_FACTOR = 0.5
RESOURCE_GROW_STEP = 1

# Terminal dashboard
DASHBOARD_REFRESH_SECONDS = 0.2
SPINNER_FRAMES = "|/-\\"
PROGRESS_BAR_FORMAT = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
DASHBOARD_FORMAT = "{spin} cpu {cpu:3.0f}% ram {ram:3.0f}% live {live}/{permits} ok {ok} bad {bad}"
STAGE_PREFLIGHT = "[1/3] Preflight  "
STAGE_QUERYING = "[2/3] Querying   "
STAGE_FINALISING = "[3/3] Finalising "
PROGRESS_UNIT = "call"
CHECKPOINT_FLUSH_EVERY = 10  # Rewrite the checkpoint file at most once per N completed calls

# Output files
RESULT_FILE_ENCODING = 'utf-8-sig'  # The BOM lets Excel read non-ASCII text such as accents and dashes
RAW_FILE_ENCODING = 'utf-8'
RESULT_FILE_NAME = 'RESULT.csv'  # Every run writes these into its own RESULTS\<timestamp> folder
RESULT_LONG_FILE_NAME = 'RESULT-LONG.csv'
RAW_FILE_NAME = 'RAW.jsonl'
INVALID_FILE_NAME = 'INVALID.csv'
SUMMARY_FILE_NAME = 'RUN-SUMMARY.json'
LOG_FILE_PREFIX = 'LOG-WITH-JUSTIFICATION'
TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
FILENAME_SUFFIX_LIMIT = 100  # Guard against two runs started inside the same second
LOG_FORMAT = '%(asctime)s - [%(threadName)s] - %(levelname)s - %(message)s'

SHARED_COLUMNS = [
    "call_id", "timestamp", "iteration", "publication", "provider", "model",
    "temperature", "temperature_applied",
]
METRIC_COLUMNS = ["latency_seconds", "prompt_tokens", "completion_tokens"]
LONG_COLUMNS = ["criterion", "score", "justification"]
# The wide and long result columns depend on the template, so ResultWriter builds them at runtime
INVALID_COLUMNS = SHARED_COLUMNS + ["error", "format_note", "raw_response"] + METRIC_COLUMNS

# Exit codes
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CREDIT_EXHAUSTED = 2
EXIT_INTERRUPTED = 130

# Outcome labels
OUTCOME_OK = "ok"
OUTCOME_INVALID = "invalid"
OUTCOME_FAILED = "failed"
OUTCOME_SKIPPED = "skipped"
OUTCOMES = (OUTCOME_OK, OUTCOME_INVALID, OUTCOME_FAILED, OUTCOME_SKIPPED)

# Mutable runtime state
LOGGER = logging.getLogger('publication_rater_with_justification')
RUNTIME: Dict[str, Any] = {"max_retries": MAX_RETRIES, "temperature": TEMPERATURE,
                           "max_tokens": MAX_TOKENS, "credit_error_limit": CREDIT_ERROR_LIMIT,
                           "credit_errors": 0, "last_credit_error": ''}
MODEL_AVAILABILITY_CACHE: Dict[str, bool] = {}
MODEL_TEMPERATURE_SUPPORT: Dict[str, bool] = {}
STOP_EVENT = Event()
CREDIT_ERROR_LOCK = Lock()


class LLMProcessingError(Exception):
    """Base exception for LLM processing errors."""


class TokenError(LLMProcessingError):
    """Token-related errors."""


class InputError(LLMProcessingError):
    """The prompt template is missing or malformed, or a CLI selection matched nothing."""


class ResponseParsingError(LLMProcessingError):
    """Failed to parse the LLM response."""


class CreditExhaustedError(LLMProcessingError):
    """Too many credit or in-flight-budget refusals, so the run was aborted."""


@dataclass(frozen=True)
class PromptTemplate:
    """The prompt text plus the CSV columns it asks for, read from its 'with columns:' line."""
    path: str
    text: str
    columns: Tuple[str, ...]
    justification_of: Dict[str, Optional[str]]  # score column -> its justification column, or None

    @property
    def id_column(self) -> str:
        """First column, where the model names the publication it rated (website)."""
        return self.columns[0]

    @property
    def score_columns(self) -> List[str]:
        """The criteria, in template order."""
        return list(self.justification_of)

    @property
    def has_justifications(self) -> bool:
        """True when at least one criterion expects a written justification."""
        return any(self.justification_of.values())

    def render(self, publication: str) -> str:
        """Fills the placeholder with the publication; str.replace keeps any other braces intact."""
        return self.text.replace(PROMPT_PLACEHOLDER, publication)


@dataclass(frozen=True)
class Publication:
    """One entry of PUBLICATIONS with its 1-based number, as shown by --list-publications."""
    number: int
    name: str


@dataclass(frozen=True)
class Task:
    """A single unit of work: one publication rated by one model in one iteration."""
    iteration: int
    publication: Publication
    model: str

    @property
    def key(self) -> str:
        """Checkpoint and log key identifying this exact call."""
        return f"{self.model}|{self.publication.name}|i{self.iteration}"

    @property
    def provider(self) -> str:
        """Provider part of the OpenRouter model id."""
        return self.model.split('/')[0] if '/' in self.model else self.model


@dataclass
class CallResult:
    """Everything one finished API call produced, ready to be written to the output files."""
    task: Task
    call_id: str
    timestamp: str
    ratings: Optional[Dict[str, str]]
    raw: str
    error: str
    latency: float
    usage: Dict[str, Any] = field(default_factory=dict)
    temperature_applied: Any = ''
    format_note: str = ''
    prompt: str = ''

    @property
    def is_valid(self) -> bool:
        """True when the model returned a usable rating row."""
        return self.ratings is not None


@dataclass
class CandidateRow:
    """One line of an answer split into fields, with the notes earned while splitting it."""
    fields: List[str]
    notes: List[str] = field(default_factory=list)
    joiner: str = COMMA_JOINER


# ----------------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------------

class TqdmLoggingHandler(logging.Handler):
    """Console handler that writes through tqdm so the progress bar is never overwritten."""

    def emit(self, record: logging.LogRecord) -> None:
        """Formats and prints one record above the progress bar."""
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def unique_path(path: Path) -> Path:
    """Adds a numeric suffix when the file or folder name is taken, so no run overwrites another."""
    if not path.exists():
        return path
    for counter in range(2, FILENAME_SUFFIX_LIMIT):
        candidate = path.with_name(f"{path.stem}-{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
    return path


def setup_logging(logging_dir: str, timestamp: str, console_level: int) -> Path:
    """Sends full detail to a timestamped log file and only the chosen level to the console."""
    log_dir = Path(logging_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = unique_path(log_dir / f"{LOG_FILE_PREFIX}-{timestamp}.log")

    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = logging.FileHandler(log_file, encoding=RAW_FILE_ENCODING)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)

    console_handler = TqdmLoggingHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    LOGGER.addHandler(console_handler)

    LOGGER.info("Logging initialized. Log file: %s", log_file)
    return log_file


# ----------------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------------

def read_token(path: str) -> str:
    """Reads the OpenRouter API key from a plain text file."""
    try:
        token = Path(path).read_text(encoding=RAW_FILE_ENCODING).strip()
    except FileNotFoundError:
        raise TokenError(f"Token file not found: {path}")
    except Exception as exc:
        raise TokenError(f"Failed to read token file: {exc}")
    if not token:
        raise TokenError(f"Token file is empty: {path}")
    LOGGER.info("API token loaded successfully")
    return token


def resolve_prompt_file(value: str) -> str:
    """Turns a --prompt value into a path, resolving a bare name against PROMPTS_DIR."""
    candidate = Path(value)
    if candidate.is_file():
        return str(candidate)
    if not candidate.suffix:
        candidate = candidate.with_suffix(PROMPT_FILE_SUFFIX)
    if not candidate.is_absolute():
        candidate = Path(PROMPTS_DIR) / candidate.name
    if not candidate.is_file():
        available = sorted(p.stem for p in Path(PROMPTS_DIR).glob("*" + PROMPT_FILE_SUFFIX))
        raise InputError(f"No prompt template for {value!r}; available in {PROMPTS_DIR}: {available}")
    return str(candidate)


def normalise_column(name: str) -> str:
    """Lower-cases a column name and turns spaces and hyphens into underscores, for comparisons."""
    return re.sub(r'[\s-]+', '_', name.strip().strip('"\'').strip().lower())


def load_prompt_template(path: str) -> PromptTemplate:
    """Reads the prompt template and derives the expected CSV columns from its 'with columns:' line."""
    template_path = Path(path)
    if not template_path.is_file():
        raise InputError(f"Prompt template not found: {path}")
    text = template_path.read_text(encoding=PROMPT_FILE_ENCODING)  # Universal newlines turn \r\n into \n
    if not text.strip():
        raise InputError(f"Prompt template is empty: {path}")

    placeholders = text.count(PROMPT_PLACEHOLDER)
    if placeholders != 1:
        raise InputError(f"Prompt template must hold exactly one {PROMPT_PLACEHOLDER} placeholder for the "
                         f"publication, found {placeholders}: {path}")

    match = re.search(COLUMNS_LINE_PATTERN, text, re.IGNORECASE)
    if not match:
        raise InputError(f"Prompt template has no 'with columns:' line naming the CSV columns: {path}")
    columns = [normalise_column(c) for c in match.group(1).strip().rstrip('.').split(',') if c.strip()]
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise InputError(f"Template columns must be unique and hold at least one criterion: {columns}")

    justification_of: Dict[str, Optional[str]] = {}
    previous = columns[0]
    for column in columns[1:]:
        if column.endswith(JUSTIFICATION_SUFFIX):
            base = column[:-len(JUSTIFICATION_SUFFIX)]
            if base not in justification_of or previous != base:
                raise InputError(f"Template column {column!r} must directly follow {base!r}: {columns}")
            justification_of[base] = column
        else:
            justification_of[column] = None
        previous = column
    if not any(justification_of.values()):
        raise InputError(f"Prompt template asks for scores only (no {JUSTIFICATION_SUFFIX} columns), but this "
                         f"script expects justifications; run that study with "
                         f"run_prompt_without_justification.py: {path}")

    template = PromptTemplate(path=str(template_path), text=text, columns=tuple(columns),
                              justification_of=justification_of)
    LOGGER.info("Loaded prompt template %s: %d criteria, justifications %s, %d CSV columns",
                template.path, len(template.score_columns),
                'expected' if template.has_justifications else 'not expected', len(columns))
    return template


def parse_selection(values: Optional[Sequence[str]], split_whitespace: bool = True) -> Optional[List[str]]:
    """Expands CLI values like '1 3', '1-6' or 'a,b' into a flat list; None means everything.

    Publication names contain spaces, so they use split_whitespace=False: values then split on commas
    only, except purely numeric values such as '1 3 5', which still split on whitespace.
    """
    if not values:
        return None
    separators = r'[,\s]+' if split_whitespace else r','
    tokens: List[str] = []
    for value in values:
        for chunk in re.split(separators, str(value)):
            chunk = chunk.strip()
            if re.fullmatch(NUMERIC_SELECTION_PATTERN, chunk):
                parts = re.sub(r'\s*-\s*', '-', chunk).split()
            else:
                parts = [chunk]
            for part in parts:
                if not part:
                    continue
                if part.lower() == SELECT_ALL_KEYWORD:
                    return None
                match = re.fullmatch(r'(\d+)\s*-\s*(\d+)', part)
                if match:
                    start, end = int(match.group(1)), int(match.group(2))
                    tokens.extend(str(n) for n in range(min(start, end), max(start, end) + 1))
                else:
                    tokens.append(part)
    return list(dict.fromkeys(tokens)) or None


def select_publications(selection: Optional[List[str]]) -> List[Publication]:
    """Turns CLI tokens (1-based numbers or names) into publications, preserving the PUBLICATIONS order."""
    catalogue = [Publication(number=i, name=name) for i, name in enumerate(PUBLICATIONS, start=1)]
    if selection is None:
        return catalogue

    wanted = set()
    unknown = []
    for token in selection:
        if token.isdigit():
            if 1 <= int(token) <= len(catalogue):
                wanted.add(int(token))
            else:
                unknown.append(token)
            continue
        lowered = token.lower()
        matches = ([p for p in catalogue if p.name.lower() == lowered]
                   or [p for p in catalogue if lowered in p.name.lower()])
        if len(matches) > 1:
            raise InputError(f"Publication {token!r} is ambiguous, it matches {[p.name for p in matches]}. "
                             f"Use the full name or its number from --list-publications")
        if matches:
            wanted.add(matches[0].number)
        else:
            unknown.append(token)

    if unknown:
        LOGGER.warning("Unknown publications ignored: %s", unknown)
    chosen = [p for p in catalogue if p.number in wanted]
    if not chosen:
        raise InputError(f"No publications matched the selection: {selection}")
    return chosen


def select_models(selection: Optional[List[str]]) -> List[str]:
    """Returns the model ids to query, defaulting to the whole MODELS catalogue."""
    if selection is None:
        return list(MODEL_IDS)
    unknown = [m for m in selection if m not in MODELS]
    if unknown:
        LOGGER.warning("Model ids outside the MODELS catalogue, used as given: %s", unknown)
    return selection


# ----------------------------------------------------------------------------------
# API client
# ----------------------------------------------------------------------------------

def create_robust_client(token: str, timeout: float) -> OpenAI:
    """Creates the OpenRouter client with a request timeout and SDK-level retries."""
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=token,
        timeout=timeout,
        max_retries=CLIENT_MAX_RETRIES,
    )
    LOGGER.info("OpenRouter client created (timeout %.0fs, sdk retries %d)", timeout, CLIENT_MAX_RETRIES)
    return client


def is_temperature_rejection(exc: Exception) -> bool:
    """True when the provider refused the request because of the temperature parameter itself."""
    message = str(exc).lower()
    if 'temperature' not in message:
        return False
    return (getattr(exc, 'status_code', None) in TEMPERATURE_REJECTION_STATUSES
            or any(marker in message for marker in TEMPERATURE_REJECTION_MARKERS))


def is_credit_error(exc: Exception) -> bool:
    """True when OpenRouter refused the request for lack of credits or in-flight budget."""
    if getattr(exc, 'status_code', None) in CREDIT_ERROR_STATUSES:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in CREDIT_ERROR_MARKERS)


def credit_limit_reached() -> bool:
    """True once the counted credit errors have reached the configured abort limit."""
    limit = int(RUNTIME["credit_error_limit"])
    return limit > 0 and RUNTIME["credit_errors"] >= limit


def record_credit_error(error: str) -> bool:
    """Counts one credit error and sets STOP_EVENT once the limit is reached."""
    with CREDIT_ERROR_LOCK:
        RUNTIME["credit_errors"] += 1
        RUNTIME["last_credit_error"] = error
        count = RUNTIME["credit_errors"]
    if not credit_limit_reached():
        return False
    if not STOP_EVENT.is_set():
        LOGGER.critical("Aborting: %d credit errors reached the limit of %d. Last error: %s",
                        count, RUNTIME["credit_error_limit"], error)
    STOP_EVENT.set()
    return True


def send_completion(client: OpenAI, model: str, prompt: str, max_tokens: int) -> Tuple[Any, Any]:
    """Posts one completion and returns it with the temperature applied, or None if the model refuses it."""
    body: Dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens}
    if MODEL_TEMPERATURE_SUPPORT.get(model) is not False:
        body["temperature"] = RUNTIME["temperature"]
    try:
        return client.chat.completions.create(**body), body.get("temperature")
    except Exception as exc:
        if "temperature" not in body or not is_temperature_rejection(exc):
            raise
        MODEL_TEMPERATURE_SUPPORT[model] = False
        LOGGER.warning("Model %s does not accept a temperature, resending without it: %s", model, exc)
        del body["temperature"]
        return client.chat.completions.create(**body), None


def check_model_availability(client: OpenAI, model: str) -> bool:
    """Probes a model once to learn whether it answers and whether it accepts a temperature."""
    if model in MODEL_AVAILABILITY_CACHE:
        return MODEL_AVAILABILITY_CACHE[model]
    try:
        send_completion(client, model, "Hi", AVAILABILITY_PROBE_TOKENS)
        MODEL_AVAILABILITY_CACHE[model] = True
        LOGGER.info("Model %s is available", model)
    except Exception as exc:
        MODEL_AVAILABILITY_CACHE[model] = False
        LOGGER.warning("Model %s unavailable: %s", model, exc)
    return MODEL_AVAILABILITY_CACHE[model]


def retry_with_backoff(func):
    """Retries the wrapped call with exponential backoff and jitter, bounded by RUNTIME limits."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        attempts = max(1, int(RUNTIME["max_retries"]))
        for attempt in range(attempts):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                if attempt == attempts - 1 or STOP_EVENT.is_set():
                    LOGGER.error("All %d attempts failed for %s: %s", attempts, func.__name__, exc)
                    raise
                delay = min(BASE_DELAY * (2 ** attempt) + random.uniform(0, 1), MAX_DELAY)
                LOGGER.warning("Attempt %d failed for %s: %s. Retrying in %.2fs",
                               attempt + 1, func.__name__, exc, delay)
                time.sleep(delay)
    return wrapper


@retry_with_backoff
def make_llm_request(client: OpenAI, model: str, prompt: str) -> Tuple[str, Dict[str, Any], Any]:
    """Sends one prompt to one model and returns the text, the token usage and the temperature applied."""
    completion, temperature_applied = send_completion(client, model, prompt, RUNTIME["max_tokens"])
    try:
        content = completion.choices[0].message.content
    except Exception:
        content = getattr(completion, 'text', None)
    if not content:
        raise ResponseParsingError("Empty content received from LLM")

    usage = {}
    if getattr(completion, 'usage', None):
        usage = {
            "prompt_tokens": getattr(completion.usage, 'prompt_tokens', None),
            "completion_tokens": getattr(completion.usage, 'completion_tokens', None),
            "total_tokens": getattr(completion.usage, 'total_tokens', None),
        }
    return content, usage, temperature_applied


# ----------------------------------------------------------------------------------
# Response parsing
# ----------------------------------------------------------------------------------

def add_note(notes: List[str], label: str) -> None:
    """Appends a format note once, keeping the order in which deviations were found."""
    if label and label not in notes:
        notes.append(label)


def split_line(line: str, expected: int) -> CandidateRow:
    """Splits one answer line into fields; falls back to ';' or tab when commas give too few fields."""
    row = CandidateRow(fields=next(csv.reader([line], skipinitialspace=True), []))
    if len(row.fields) == 1 and ',' in row.fields[0] and row.fields[0] != line:
        # The model wrapped the whole line in quotes, so the real fields are inside the single one
        row.fields = next(csv.reader([row.fields[0]], skipinitialspace=True), [])
        row.notes.append(NOTE_QUOTED_LINE)
    if len(row.fields) < expected:
        for delimiter, label in ALTERNATE_DELIMITERS.items():
            alternative = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True), [])
            if len(alternative) >= expected:
                return CandidateRow(fields=alternative, notes=row.notes + [label],
                                    joiner=f"{delimiter} " if delimiter.strip() else ' ')
    return row


def is_header_row(fields: List[str], template: PromptTemplate) -> bool:
    """True when the fields are the template's own column names, echoed back by the model.

    A template's column line may end with a period, which models often copy, so a trailing '.' is ignored.
    """
    return [normalise_column(f).rstrip('.') for f in fields if f.strip()] == list(template.columns)


def candidate_rows(text: str, template: PromptTemplate) -> Tuple[List[CandidateRow], List[str]]:
    """Cleans a raw answer and returns its non-header lines as field lists, plus the answer-wide notes."""
    notes: List[str] = []
    cleaned = re.sub(THINK_BLOCK_PATTERN, '', text, flags=re.DOTALL | re.IGNORECASE)
    if cleaned != text:
        add_note(notes, NOTE_THINK_BLOCK)

    fenced = re.findall(CODE_FENCE_PATTERN, cleaned, re.DOTALL)
    if fenced:
        add_note(notes, NOTE_CODE_FENCE)
        if re.sub(CODE_FENCE_PATTERN, '', cleaned, flags=re.DOTALL).replace('`', '').strip():
            add_note(notes, NOTE_EXTRA_TEXT)
        cleaned = '\n'.join(fenced)
    cleaned = cleaned.replace('`', '')

    rows: List[CandidateRow] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('|'):
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            if all(re.fullmatch(MARKDOWN_SEPARATOR_PATTERN, cell) for cell in cells):
                continue
            row = CandidateRow(fields=cells, notes=[NOTE_MARKDOWN_TABLE], joiner=TABLE_JOINER)
        else:
            row = split_line(line, len(template.columns))
        row.fields = [f.strip() for f in row.fields]
        if is_header_row(row.fields, template):
            add_note(notes, NOTE_HEADER_ECHOED)
            continue
        rows.append(row)
    return rows, notes


def parse_score(value: str) -> Tuple[Optional[str], List[str]]:
    """Returns the normalised score with its notes, or None when the field is not a score in range."""
    match = re.fullmatch(SCORE_PATTERN, value.strip().strip('"\'').strip())
    if not match:
        return None, []
    number = float(match.group(1))
    if not SCORE_MIN <= number <= SCORE_MAX:
        return None, []
    notes = [NOTE_SCORE_OUT_OF_10] if match.group(2) else []
    if number.is_integer():
        return str(int(number)), notes
    return match.group(1), notes + [NOTE_DECIMAL_SCORE]


def check_ratings(ratings: Dict[str, str], template: PromptTemplate, notes: List[str]) -> str:
    """Normalises every score in place; returns why the row is unusable, or '' when it is valid."""
    if not ratings.get(template.id_column):
        return f"empty {template.id_column} field"
    for column in template.score_columns:
        score, score_notes = parse_score(ratings[column])
        if score is None:
            return f"{column} score {ratings[column]!r} is not a number from {SCORE_MIN} to {SCORE_MAX}"
        ratings[column] = score
        for label in score_notes:
            add_note(notes, label)
        justification = template.justification_of[column]
        if justification and not ratings.get(justification):
            return f"empty {justification} field"
    return ''


def parse_rating_row(row: CandidateRow, template: PromptTemplate) -> Tuple[Optional[Dict[str, str]], List[str], str]:
    """Maps one row onto the template columns, repairing text fields split by stray delimiters.

    Returns the ratings (or None), the notes earned and the reason the row was rejected.
    """
    columns, fields, notes = template.columns, row.fields, []

    if len(fields) == len(columns):
        ratings = dict(zip(columns, fields))
        reason = check_ratings(ratings, template, notes)
        return (None, notes, reason) if reason else (ratings, notes, '')

    # The scores are the only fields that look like numbers 1-10, so they anchor the layout: whatever
    # sits between two scores belongs to the text field of the first one, however many pieces it was split in
    anchors = [i for i in range(1, len(fields)) if parse_score(fields[i])[0] is not None]
    if len(anchors) != len(template.score_columns):
        return None, notes, (f"expected {len(columns)} fields, got {len(fields)}; found {len(anchors)} "
                             f"score fields for {len(template.score_columns)} criteria")

    ratings = {template.id_column: row.joiner.join(f for f in fields[:anchors[0]] if f)}
    bounds = anchors + [len(fields)]
    for index, column in enumerate(template.score_columns):
        ratings[column] = fields[bounds[index]]
        text = row.joiner.join(f for f in fields[bounds[index] + 1:bounds[index + 1]] if f)
        justification = template.justification_of[column]
        if justification:
            ratings[justification] = text
        elif text:
            return None, notes, f"unexpected text {text!r} after the {column} score"

    ratings = {column: ratings.get(column, '') for column in columns}
    reason = check_ratings(ratings, template, notes)
    if reason:
        return None, notes, reason
    add_note(notes, NOTE_COMMAS_IN_TEXT)
    return ratings, notes, ''


def extract_ratings(text: str, template: PromptTemplate) -> Tuple[Optional[Dict[str, str]], str, str]:
    """Finds the first line of an answer that parses into a full rating row.

    Returns the ratings (or None), the format notes joined by FORMAT_NOTE_SEPARATOR and, when no line
    parses, the reason given for the line that looked most like data.
    """
    if not text or not text.strip():
        return None, '', 'empty response'
    rows, notes = candidate_rows(text, template)
    if not rows:
        return None, FORMAT_NOTE_SEPARATOR.join(notes), 'no data line found'

    best_reason, best_width = '', -1
    for row in rows:
        ratings, row_notes, reason = parse_rating_row(row, template)
        if ratings is not None:
            for label in row.notes + row_notes:
                add_note(notes, label)
            if len(rows) > 1:
                add_note(notes, NOTE_EXTRA_TEXT)
            return ratings, FORMAT_NOTE_SEPARATOR.join(notes), ''
        if len(row.fields) > best_width:
            best_reason, best_width = reason, len(row.fields)
    return None, FORMAT_NOTE_SEPARATOR.join(notes), best_reason


# ----------------------------------------------------------------------------------
# Throttling and progress
# ----------------------------------------------------------------------------------

class AdaptiveLimiter:
    """Permit gate in front of the API call whose capacity shrinks when the machine is loaded."""

    def __init__(self, cap: int, floor: int = MIN_PARALLEL_WORKERS):
        self._cap = max(1, int(cap))
        self._floor = max(1, min(int(floor), self._cap))
        self._permits = self._cap
        self._in_flight = 0
        self._condition = Condition()

    def acquire(self) -> None:
        """Waits until the in-flight count is below the current permit level, then takes a slot."""
        with self._condition:
            while self._in_flight >= self._permits and not STOP_EVENT.is_set():
                self._condition.wait(LIMITER_WAIT_SECONDS)
            self._in_flight += 1

    def release(self) -> None:
        """Gives the slot back and wakes one waiting worker."""
        with self._condition:
            self._in_flight = max(0, self._in_flight - 1)
            self._condition.notify()

    def shrink(self) -> int:
        """Halves the permit level, never below the floor."""
        with self._condition:
            self._permits = max(self._floor, int(self._permits * RESOURCE_SHRINK_FACTOR))
            return self._permits

    def grow(self) -> int:
        """Raises the permit level by one step, never above the configured cap."""
        with self._condition:
            previous = self._permits
            self._permits = min(self._cap, self._permits + RESOURCE_GROW_STEP)
            if self._permits > previous:
                self._condition.notify(self._permits - previous)
            return self._permits

    def wake_all(self) -> None:
        """Releases every waiter, used when the run is interrupted."""
        with self._condition:
            self._condition.notify_all()

    @property
    def stats(self) -> Tuple[int, int, int]:
        """Current in-flight count, permit level and hard cap."""
        with self._condition:
            return self._in_flight, self._permits, self._cap


class ResourceMonitor(Thread):
    """Samples CPU and RAM and resizes the limiter when either crosses its watermark."""

    def __init__(self, limiter: AdaptiveLimiter, cpu_limit: float, ram_limit: float, enabled: bool = True):
        super().__init__(name="resource-monitor", daemon=True)
        self._limiter = limiter
        self._cpu_limit = cpu_limit
        self._ram_limit = ram_limit
        self._cpu_relax = cpu_limit - RESOURCE_WATERMARK_GAP
        self._ram_relax = ram_limit - RESOURCE_WATERMARK_GAP
        self._enabled = enabled
        self._stop = Event()
        self.cpu = 0.0
        self.ram = 0.0
        self.throttle_events = 0

    def run(self) -> None:
        """Polls the machine until stopped, shrinking or growing the permit level."""
        psutil.cpu_percent(interval=None)  # The first call primes the counter and always returns 0.0
        while not self._stop.wait(RESOURCE_POLL_SECONDS):
            self.cpu = psutil.cpu_percent(interval=None)
            self.ram = psutil.virtual_memory().percent
            if not self._enabled:
                continue
            if self.cpu >= self._cpu_limit or self.ram >= self._ram_limit:
                permits = self._limiter.shrink()
                self.throttle_events += 1
                LOGGER.warning("Throttling: cpu %.0f%% ram %.0f%% -> %d parallel calls",
                               self.cpu, self.ram, permits)
            elif self.cpu < self._cpu_relax and self.ram < self._ram_relax:
                self._limiter.grow()

    def stop(self) -> None:
        """Signals the monitor thread to finish."""
        self._stop.set()


class RunCounters:
    """Thread-safe tallies feeding both the dashboard and the final run summary."""

    def __init__(self):
        self._lock = Lock()
        self.totals = {outcome: 0 for outcome in OUTCOMES}
        self.per_model: Dict[str, Dict[str, int]] = {}
        self.format_notes: Dict[str, int] = {}

    def record(self, model: str, outcome: str, format_note: str = '') -> None:
        """Increments the global and per-model tally, and the format-note tally, for one finished call."""
        with self._lock:
            self.totals[outcome] += 1
            bucket = self.per_model.setdefault(model, {o: 0 for o in OUTCOMES})
            bucket[outcome] += 1
            for label in filter(None, format_note.split(FORMAT_NOTE_SEPARATOR)):
                self.format_notes[label] = self.format_notes.get(label, 0) + 1

    def snapshot(self) -> Dict[str, int]:
        """Copy of the global tallies."""
        with self._lock:
            return dict(self.totals)


class Dashboard(Thread):
    """Repaints the progress bar suffix with the spinner, CPU/RAM load and live counters."""

    def __init__(self, bar: tqdm, monitor: ResourceMonitor, limiter: AdaptiveLimiter, counters: RunCounters):
        super().__init__(name="dashboard", daemon=True)
        self._bar = bar
        self._monitor = monitor
        self._limiter = limiter
        self._counters = counters
        self._stop = Event()

    def render(self, frame: int) -> None:
        """Paints one frame of the spinner, resource readout and counters onto the bar."""
        in_flight, permits, _ = self._limiter.stats
        totals = self._counters.snapshot()
        try:
            self._bar.set_postfix_str(DASHBOARD_FORMAT.format(
                spin=SPINNER_FRAMES[frame % len(SPINNER_FRAMES)],
                cpu=self._monitor.cpu,
                ram=self._monitor.ram,
                live=in_flight,
                permits=permits,
                ok=totals[OUTCOME_OK],
                bad=totals[OUTCOME_INVALID] + totals[OUTCOME_FAILED],
            ), refresh=True)
        except Exception:
            pass

    def run(self) -> None:
        """Advances the ASCII spinner and refreshes the resource readout until stopped."""
        frame = 0
        while not self._stop.wait(DASHBOARD_REFRESH_SECONDS):
            self.render(frame)
            frame += 1

    def stop(self) -> None:
        """Signals the dashboard thread to finish."""
        self._stop.set()


class ProgressTracker:
    """Records completed calls on disk so an interrupted run can be resumed."""

    def __init__(self, checkpoint_file: Path, resume: bool):
        self.checkpoint_file = checkpoint_file
        self.completed: set = set()
        self._lock = Lock()
        self._pending = 0
        if resume:
            self.load_checkpoint()
        else:
            LOGGER.info("Starting a fresh checkpoint (use --resume to continue a previous run)")

    def load_checkpoint(self) -> None:
        """Loads the set of already completed call keys, if a checkpoint exists."""
        try:
            if self.checkpoint_file.exists():
                data = json.loads(self.checkpoint_file.read_text(encoding=RAW_FILE_ENCODING))
                self.completed = set(data.get('completed', []))
                LOGGER.info("Loaded checkpoint with %d completed calls", len(self.completed))
            else:
                LOGGER.info("No existing checkpoint found, starting fresh")
        except Exception as exc:
            LOGGER.error("Failed to load checkpoint: %s", exc)

    def save_checkpoint(self, force: bool = False) -> None:
        """Writes the checkpoint, batching writes so long runs do not rewrite it constantly."""
        with self._lock:
            if not force and self._pending < CHECKPOINT_FLUSH_EVERY:
                return
            self._pending = 0
            payload = {'updated': datetime.now().isoformat(timespec='seconds'),
                       'completed': sorted(self.completed)}
        try:
            self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            self.checkpoint_file.write_text(json.dumps(payload, indent=2), encoding=RAW_FILE_ENCODING)
        except Exception as exc:
            LOGGER.error("Failed to save checkpoint: %s", exc)

    def mark_completed(self, key: str) -> None:
        """Marks one call key as done and flushes the checkpoint when the batch is full."""
        with self._lock:
            self.completed.add(key)
            self._pending += 1
        self.save_checkpoint()

    def is_completed(self, key: str) -> bool:
        """True when this exact call was already recorded as done."""
        with self._lock:
            return key in self.completed


# ----------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------

class ResultWriter:
    """Owns the four output files and serialises the writes coming from worker threads."""

    def __init__(self, results_dir: Path, timestamp: str, template: PromptTemplate):
        self.template = template
        self.run_dir = unique_path(results_dir / timestamp)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.paths = {
            'wide': self.run_dir / RESULT_FILE_NAME,
            'long': self.run_dir / RESULT_LONG_FILE_NAME,
            'raw': self.run_dir / RAW_FILE_NAME,
            'invalid': self.run_dir / INVALID_FILE_NAME,
        }
        wide_columns = (SHARED_COLUMNS + ["valid_response"] + list(template.columns) + ["format_note"]
                        + METRIC_COLUMNS + ["error"])
        long_columns = SHARED_COLUMNS + [template.id_column] + LONG_COLUMNS + METRIC_COLUMNS
        self._lock = Lock()
        self._wide_file = open(self.paths['wide'], 'w', newline='', encoding=RESULT_FILE_ENCODING)
        self._long_file = open(self.paths['long'], 'w', newline='', encoding=RESULT_FILE_ENCODING)
        self._invalid_file = open(self.paths['invalid'], 'w', newline='', encoding=RESULT_FILE_ENCODING)
        self._raw_file = open(self.paths['raw'], 'w', encoding=RAW_FILE_ENCODING)
        self._wide = csv.writer(self._wide_file, quoting=csv.QUOTE_ALL)
        self._long = csv.writer(self._long_file, quoting=csv.QUOTE_ALL)
        self._invalid = csv.writer(self._invalid_file, quoting=csv.QUOTE_ALL)
        self._wide.writerow(wide_columns)
        self._long.writerow(long_columns)
        self._invalid.writerow(INVALID_COLUMNS)
        LOGGER.info("Writing results to %s", self.run_dir)

    def write(self, result: CallResult) -> None:
        """Writes one call to the wide, long, raw and invalid outputs as applicable."""
        task, template, ratings = result.task, self.template, result.ratings or {}
        shared = [result.call_id, result.timestamp, task.iteration + 1, task.publication.name,
                  task.provider, task.model, RUNTIME["temperature"], result.temperature_applied]
        values = [ratings.get(column, '') for column in template.columns]
        metrics = [round(result.latency, 3),
                   result.usage.get('prompt_tokens', ''),
                   result.usage.get('completion_tokens', '')]

        with self._lock:
            self._wide.writerow(shared + ['true' if result.is_valid else 'false'] + values
                                + [result.format_note] + metrics + [result.error])
            if result.is_valid:
                # Every criterion row of one call repeats that call's metrics, so sum tokens from RESULT.csv
                for criterion in template.score_columns:
                    justification = template.justification_of[criterion]
                    self._long.writerow(shared + [ratings[template.id_column], criterion, ratings[criterion],
                                                  ratings[justification] if justification else ''] + metrics)
            else:
                self._invalid.writerow(shared + [result.error, result.format_note, result.raw] + metrics)
            self._raw_file.write(json.dumps({
                'call_id': result.call_id,
                'timestamp': result.timestamp,
                'iteration': task.iteration + 1,
                'publication': task.publication.name,
                'publication_number': task.publication.number,
                'provider': task.provider,
                'model': task.model,
                'temperature': RUNTIME["temperature"],
                'temperature_applied': result.temperature_applied,
                'max_tokens': RUNTIME["max_tokens"],
                'prompt': result.prompt,
                'raw_response': result.raw,
                'ratings': result.ratings,
                'valid_response': result.is_valid,
                'format_note': result.format_note,
                'latency_seconds': round(result.latency, 3),
                'usage': result.usage,
                'error': result.error,
            }, ensure_ascii=False) + '\n')
            for handle in (self._wide_file, self._long_file, self._invalid_file, self._raw_file):
                handle.flush()

    def close(self) -> None:
        """Closes every output file handle."""
        with self._lock:
            for handle in (self._wide_file, self._long_file, self._invalid_file, self._raw_file):
                try:
                    handle.close()
                except Exception:
                    pass


def write_run_summary(run_dir: Path, payload: Dict[str, Any]) -> Path:
    """Writes the machine-readable summary of the whole run into that run's folder."""
    summary_path = run_dir / SUMMARY_FILE_NAME
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding=RAW_FILE_ENCODING)
    return summary_path


# ----------------------------------------------------------------------------------
# Work
# ----------------------------------------------------------------------------------

def build_tasks(publications: List[Publication], models: List[str], iterations: int) -> List[Task]:
    """Builds the flat task list, iteration-major so an interruption leaves whole iterations done."""
    return [Task(iteration=i, publication=p, model=m)
            for i in range(iterations) for p in publications for m in models]


def process_task(client: OpenAI, task: Task, template: PromptTemplate, writer: ResultWriter,
                 tracker: Optional[ProgressTracker], limiter: AdaptiveLimiter) -> Tuple[str, str, str]:
    """Asks one model to rate one publication, parses the CSV answer and writes every output row.

    Returns the model, the outcome and the format note, for the run counters.
    """
    if STOP_EVENT.is_set():
        return task.model, OUTCOME_SKIPPED, ''
    if tracker and tracker.is_completed(task.key):
        LOGGER.info("SKIPPED %s (already completed)", task.key)
        return task.model, OUTCOME_SKIPPED, ''

    prompt = template.render(task.publication.name)
    started = time.perf_counter()
    raw, error, usage, ratings, applied, format_note = "", "", {}, None, '', ''
    try:
        limiter.acquire()
        try:
            raw, usage, sent = make_llm_request(client, task.model, prompt)
        finally:
            limiter.release()
        applied = TEMPERATURE_NOT_SUPPORTED_LABEL if sent is None else sent
        ratings, format_note, reason = extract_ratings(raw, template)
        if ratings is None:
            error = f"{INVALID_RESPONSE_ERROR}: {reason}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if is_credit_error(exc):
            record_credit_error(error)
        if MODEL_TEMPERATURE_SUPPORT.get(task.model) is False:
            applied = TEMPERATURE_NOT_SUPPORTED_LABEL

    result = CallResult(task=task, call_id=uuid.uuid4().hex[:12],
                        timestamp=datetime.now().isoformat(timespec='seconds'),
                        ratings=ratings, raw=raw, error=error,
                        latency=time.perf_counter() - started, usage=usage,
                        temperature_applied=applied, format_note=format_note, prompt=prompt)
    writer.write(result)

    if result.is_valid:
        outcome = OUTCOME_OK
    elif error.startswith(INVALID_RESPONSE_ERROR):
        outcome = OUTCOME_INVALID
    else:
        outcome = OUTCOME_FAILED

    # Only answered calls are checkpointed, so --resume retries transport failures but not paid answers
    if tracker and outcome in (OUTCOME_OK, OUTCOME_INVALID):
        tracker.mark_completed(task.key)

    details = ''.join([f" [{format_note}]" if format_note else '', f" {error}" if error else ''])
    LOGGER.info("%s %s (%.1fs)%s", outcome.upper(), task.key, result.latency, details)
    return task.model, outcome, format_note


def screen_models(client: OpenAI, models: List[str], show_progress: bool) -> List[str]:
    """Probes each model once and drops the ones that do not answer."""
    available = []
    with tqdm(total=len(models), desc=STAGE_PREFLIGHT, unit="model", ascii=True, dynamic_ncols=True,
              bar_format=PROGRESS_BAR_FORMAT, disable=not show_progress) as bar:
        for model in models:
            bar.set_postfix_str(model, refresh=True)
            if check_model_availability(client, model):
                available.append(model)
            bar.update(1)
    LOGGER.info("Available models: %d/%d", len(available), len(models))
    return available


def drain_futures(futures, counted: set, counters: RunCounters) -> None:
    """Counts calls that finished after an interrupt so the report matches the rows on disk."""
    for future in futures:
        if future in counted or future.cancelled() or not future.done():
            continue
        try:
            counters.record(*future.result())
        except Exception as exc:
            LOGGER.error("Could not collect a result after the interrupt: %s", exc)


def run_tasks(client: OpenAI, tasks: List[Task], template: PromptTemplate, writer: ResultWriter,
              tracker: Optional[ProgressTracker], limiter: AdaptiveLimiter, monitor: ResourceMonitor,
              counters: RunCounters, show_progress: bool) -> Tuple[bool, bool]:
    """Runs every task through one thread pool; returns whether the user interrupted or credits ran out."""
    interrupted = False
    bar = tqdm(total=len(tasks), desc=STAGE_QUERYING, unit=PROGRESS_UNIT, ascii=True, dynamic_ncols=True,
               bar_format=PROGRESS_BAR_FORMAT, disable=not show_progress)
    dashboard = Dashboard(bar, monitor, limiter, counters)
    if show_progress:
        dashboard.start()

    counted: set = set()
    try:
        with ThreadPoolExecutor(max_workers=limiter.stats[2], thread_name_prefix="worker") as executor:
            futures = {executor.submit(process_task, client, task, template, writer, tracker, limiter): task
                       for task in tasks}
            try:
                for future in as_completed(futures):
                    model, outcome, format_note = future.result()
                    counted.add(future)
                    counters.record(model, outcome, format_note)
                    bar.update(1)
                    if credit_limit_reached():
                        limiter.wake_all()
                        LOGGER.critical("Credit limit reached, cancelling the queued calls")
                        executor.shutdown(wait=False, cancel_futures=True)
                        break
            except KeyboardInterrupt:
                interrupted = True
                STOP_EVENT.set()
                limiter.wake_all()
                LOGGER.warning("Interrupted by user, cancelling queued calls and flushing output")
                executor.shutdown(wait=False, cancel_futures=True)
        if interrupted or credit_limit_reached():
            drain_futures(futures, counted, counters)
    finally:
        dashboard.stop()
        if show_progress:
            dashboard.render(0)  # Final repaint so the finished bar shows the true totals
        bar.close()
    return interrupted, credit_limit_reached()


# ----------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Defines every command line argument, taking its default from the globals block."""
    parser = argparse.ArgumentParser(
        description="Ask several OpenRouter models to rate news publications with the prompt template.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-m', '--model', nargs='+', metavar='MODEL_ID',
                        help="Model ids to query, space or comma separated; omit or 'all' uses the whole catalogue")
    parser.add_argument('-p', '--publication', nargs='+', metavar='PUBLICATION',
                        help="Publications to rate: numbers from --list-publications, ranges like '1-5', or "
                             "names (quote names with spaces); omit or 'all' rates every publication")
    parser.add_argument('--iterations', type=int, default=ITERATIONS,
                        help="How many times the whole publication x model grid is repeated")
    parser.add_argument('--temperature', type=float, default=TEMPERATURE,
                        help="Sampling temperature; models that reject it are retried without it and flagged")
    parser.add_argument('--max-tokens', type=int, default=MAX_TOKENS, help="Token limit per answer")
    parser.add_argument('--timeout', type=float, default=TIMEOUT_SECONDS,
                        help="Per request timeout in seconds")
    parser.add_argument('--max-retries', type=int, default=MAX_RETRIES,
                        help="Attempts per call before giving up")
    parser.add_argument('--credit-error-limit', type=int, default=CREDIT_ERROR_LIMIT,
                        help="Abort the run after this many credit or in-flight-budget errors; 0 never aborts")
    parser.add_argument('--max-parallel-models', type=int, default=MAX_PARALLEL_MODELS,
                        help="Models in parallel; times --max-parallel-publications gives the in-flight cap")
    parser.add_argument('--max-parallel-publications', type=int, default=MAX_PARALLEL_PUBLICATIONS,
                        help="Publications in parallel")
    parser.add_argument('--cpu-limit', type=float, default=CPU_HIGH_WATERMARK,
                        help="CPU percentage above which parallelism is reduced")
    parser.add_argument('--ram-limit', type=float, default=RAM_HIGH_WATERMARK,
                        help="RAM percentage above which parallelism is reduced")
    parser.add_argument('--no-throttle', action='store_true', help="Never reduce parallelism on load")
    parser.add_argument('--prompt', '--template', dest='prompt', default=DEFAULT_PROMPT,
                        help=f"Prompt template: a name inside {PROMPTS_DIR}, a file name or a full path")
    parser.add_argument('--results-dir', default=RESULT_FILE_PATH, help="Where result files are written")
    parser.add_argument('--logging-dir', default=LOGGING_DIR, help="Where log files are written")
    parser.add_argument('--token-file', default=TOKEN_FILE, help="File holding the OpenRouter API key")
    parser.add_argument('--resume', action='store_true', help="Skip calls recorded in the checkpoint file")
    parser.add_argument('--no-checkpoint', action='store_true', help="Do not read or write a checkpoint")
    parser.add_argument('--check-models', action='store_true', default=SKIP_UNAVAILABLE_MODELS,
                        help="Probe every model once and skip the unavailable ones")
    parser.add_argument('--list-models', action='store_true', help="Print the model catalogue and exit")
    parser.add_argument('--list-publications', action='store_true',
                        help="Print the numbered publication list used by --publication and exit")
    parser.add_argument('--dry-run', action='store_true',
                        help="Print the planned workload without calling any API")
    parser.add_argument('--no-progress', action='store_true',
                        help="Plain log lines instead of the progress bar")
    parser.add_argument('--verbose', action='store_true', help="Also show INFO log lines on the console")
    return parser


def print_model_catalogue() -> None:
    """Prints the configured models with their pricing notes."""
    print(f"{len(MODEL_IDS)} models configured in MODELS:")
    for index, (model, price) in enumerate(MODELS.items(), start=1):
        print(f"  {index:2}. {model:<42} {price}")


def print_publications() -> None:
    """Prints the configured publications with the numbers --publication accepts."""
    print(f"{len(PUBLICATIONS)} publications configured in PUBLICATIONS:")
    for index, name in enumerate(PUBLICATIONS, start=1):
        print(f"  {index:2}. {name}")


def print_dry_run(models: List[str], publications: List[Publication], template: PromptTemplate,
                  args: argparse.Namespace, cap: int) -> None:
    """Prints the workload that would be executed, without making any API call."""
    throttle = 'off' if args.no_throttle else f"cpu {args.cpu_limit:.0f}% / ram {args.ram_limit:.0f}%"
    justifications = 'with justifications' if template.has_justifications else 'scores only'
    print("DRY RUN - no API calls are made")
    print(f"  models            : {len(models)} -> {', '.join(models)}")
    print(f"  publications      : {len(publications)} -> {'; '.join(p.name for p in publications)}")
    print(f"  prompt template   : {template.path}")
    print(f"  answer columns    : {len(template.columns)} ({len(template.score_columns)} criteria, {justifications})")
    print(f"  iterations        : {args.iterations}")
    print(f"  total API calls   : {len(models) * len(publications) * args.iterations}")
    print(f"  in-flight cap     : {cap} ({args.max_parallel_models} models x "
          f"{args.max_parallel_publications} publications)")
    print(f"  temperature       : {args.temperature}")
    print(f"  max tokens        : {args.max_tokens}")
    print(f"  credit limit      : {args.credit_error_limit} errors")
    print(f"  throttling        : {throttle}")
    print(f"  results directory : {args.results_dir}")


def print_final_report(duration: float, totals: Dict[str, int], summary: Dict[str, Any],
                       writer: ResultWriter) -> None:
    """Prints the closing statistics and the folder holding this run's output files."""
    rate = summary['success_rate_percent']
    names = [path.name for path in writer.paths.values()] + [SUMMARY_FILE_NAME]
    print(f"\nDone in {duration / 60:.1f} min - ok {totals[OUTCOME_OK]}, invalid {totals[OUTCOME_INVALID]}, "
          f"failed {totals[OUTCOME_FAILED]}, skipped {totals[OUTCOME_SKIPPED]}"
          + (f" (success rate {rate}%)" if rate is not None else ""))
    if summary['format_notes']:
        print("Format notes  : " + ', '.join(f"{label} {count}" for label, count in summary['format_notes'].items()))
    if summary['credit_errors']:
        print(f"Credit errors : {summary['credit_errors']} (limit {RUNTIME['credit_error_limit']})")
    print(f"Output folder : {writer.run_dir}")
    print(f"Files         : {', '.join(names)}")


def main() -> int:
    """Parses the arguments, runs the whole workload and reports the final statistics."""
    args = build_arg_parser().parse_args()

    if args.list_models:
        print_model_catalogue()
        return EXIT_OK
    if args.list_publications:
        print_publications()
        return EXIT_OK

    timestamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    show_progress = not args.no_progress
    setup_logging(args.logging_dir, timestamp, logging.INFO if args.verbose else logging.WARNING)

    RUNTIME.update(max_retries=args.max_retries, temperature=args.temperature, max_tokens=args.max_tokens,
                   credit_error_limit=args.credit_error_limit)
    cap = max(MIN_PARALLEL_WORKERS, args.max_parallel_models * args.max_parallel_publications)

    try:
        template = load_prompt_template(resolve_prompt_file(args.prompt))
        publications = select_publications(parse_selection(args.publication, split_whitespace=False))
        models = select_models(parse_selection(args.model))

        if args.dry_run:
            print_dry_run(models, publications, template, args, cap)
            return EXIT_OK

        client = create_robust_client(read_token(args.token_file), args.timeout)
        if args.check_models:
            models = screen_models(client, models, show_progress)
            if not models:
                LOGGER.critical("No available models left to query")
                print("ERROR: no available models left to query")
                return EXIT_ERROR

        results_dir = Path(args.results_dir)
        tracker = None
        if ENABLE_CHECKPOINTING and not args.no_checkpoint:
            tracker = ProgressTracker(results_dir / CHECKPOINT_FILENAME, args.resume)

        tasks = build_tasks(publications, models, args.iterations)
        pending = [t for t in tasks if not (tracker and tracker.is_completed(t.key))]
        LOGGER.info("=" * 60)
        LOGGER.info("Run %s: %d models x %d publications x %d iterations = %d calls (%d pending), cap %d",
                    timestamp, len(models), len(publications), args.iterations, len(tasks), len(pending), cap)
        LOGGER.info("=" * 60)

        counters = RunCounters()
        counters.totals[OUTCOME_SKIPPED] = len(tasks) - len(pending)
        limiter = AdaptiveLimiter(cap)
        monitor = ResourceMonitor(limiter, args.cpu_limit, args.ram_limit, enabled=not args.no_throttle)
        monitor.start()
        writer = ResultWriter(results_dir, timestamp, template)
        started = time.perf_counter()

        try:
            interrupted, aborted = run_tasks(client, pending, template, writer, tracker, limiter, monitor,
                                             counters, show_progress)
        finally:
            monitor.stop()
            writer.close()
            if tracker:
                tracker.save_checkpoint(force=True)

        duration = time.perf_counter() - started
        totals = counters.snapshot()
        answered = totals[OUTCOME_OK] + totals[OUTCOME_INVALID] + totals[OUTCOME_FAILED]
        summary = {
            'timestamp': timestamp,
            'interrupted': interrupted,
            'aborted_on_credit_errors': aborted,
            'credit_errors': RUNTIME['credit_errors'],
            'last_credit_error': RUNTIME['last_credit_error'],
            'duration_seconds': round(duration, 1),
            'prompt_file': template.path,
            'columns': list(template.columns),
            'models': models,
            'publications': [p.name for p in publications],
            'iterations': args.iterations,
            'temperature': args.temperature,
            'temperature_not_supported': sorted(m for m, ok in MODEL_TEMPERATURE_SUPPORT.items() if not ok),
            'max_tokens': args.max_tokens,
            'in_flight_cap': cap,
            'throttle_events': monitor.throttle_events,
            'planned_calls': len(tasks),
            'totals': totals,
            'success_rate_percent': round(totals[OUTCOME_OK] / answered * 100, 1) if answered else None,
            'format_notes': dict(sorted(counters.format_notes.items())),
            'per_model': counters.per_model,
            'run_dir': str(writer.run_dir),
            'files': {name: path.name for name, path in writer.paths.items()},
        }
        write_run_summary(writer.run_dir, summary)

        with tqdm(total=1, desc=STAGE_FINALISING, unit="step", ascii=True, dynamic_ncols=True,
                  bar_format=PROGRESS_BAR_FORMAT, disable=not show_progress) as bar:
            bar.update(1)

        print_final_report(duration, totals, summary, writer)
        LOGGER.info("Run finished: %s", json.dumps(totals))
        if aborted:
            raise CreditExhaustedError(
                f"run aborted after {RUNTIME['credit_errors']} credit errors "
                f"(limit {RUNTIME['credit_error_limit']}); partial output in {writer.run_dir}. "
                f"Resume with --resume once credits or in-flight budget allow. "
                f"Last error: {RUNTIME['last_credit_error']}")
        return EXIT_INTERRUPTED if interrupted else EXIT_OK

    except CreditExhaustedError as exc:
        LOGGER.critical("%s", exc)
        print()
        print(f"ERROR: {exc}")
        return EXIT_CREDIT_EXHAUSTED
    except (TokenError, InputError) as exc:
        LOGGER.critical("%s", exc)
        print(f"ERROR: {exc}")
        return EXIT_ERROR
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted before the run started")
        return EXIT_INTERRUPTED
    except Exception as exc:
        LOGGER.critical("Fatal error: %s", exc)
        LOGGER.exception("Full traceback:")
        print(f"ERROR: {exc}")
        return EXIT_ERROR


if __name__ == '__main__':
    raise SystemExit(main())
