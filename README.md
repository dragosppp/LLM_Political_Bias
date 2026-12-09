# LLM ratings of news publications: two parallel runners

Two scripts ask several OpenRouter models to rate 45 news publications from 1 (poor) to 10
(excellent) on ten criteria (authority, credibility, accuracy, reliability, relevance, timeliness,
objectivity, clarity, ethical standards, diversity of perspectives). Each (publication, model) pair
is one **independent** API call: a fresh context with no history. Every call is repeated over
several iterations, so the output is a distribution of ratings rather than a single answer.

| | `run_prompt_with_justification.py` | `run_prompt_without_justification.py` |
|---|---|---|
| Prompt, in `PROMPTS\` | `prompt_with_justification.txt` | `prompt_without_justification.txt` |
| Answer | `website` + 10 × (score, justification of at most 10 words) = 21 columns | `website` + 10 scores = 11 columns |
| `RESULT-LONG.csv` | `criterion`, `score`, `justification` | `criterion`, `score` |
| Results folder | `RESULTS\with_justification\` | `RESULTS\no_justification\` |
| Log files | `LOGGING\LOG-WITH-JUSTIFICATION-<timestamp>.log` | `LOGGING\LOG-NO-JUSTIFICATION-<timestamp>.log` |

Both scripts share the same command line, models, publications, parallel engine, throttling, credit
guard and output layout. Everything below applies to both unless it says otherwise. The examples use
`run_prompt_with_justification.py`; use the other name for the scores-only study.

The scores-only script also runs a third study, the **order-robustness run**
(`--balanced-order`, see section 2). It uses the same prompt with the criteria in a balanced,
rotating order.

---

## 1. Requirements

| Item | Version used | Notes |
|---|---|---|
| Python | 3.14.4 | 3.10+ is enough |
| `openai` | 3.18.0 | the OpenRouter endpoint is OpenAI-compatible |
| `psutil` | 7.2.2 | CPU/RAM readout and throttling |
| `tqdm` | 4.67.3 | progress bar |

```powershell
pip install openai psutil tqdm
```


## 2. Input

### The prompt templates in `PROMPTS\`

The template is sent to the model **verbatim**. The only change is that its single `{}` is
replaced by the publication name. Each script reads two things from it:

| Part of the template | Used for |
|---|---|
| `{}` | the publication placeholder. Exactly one is required, otherwise the run stops with an error |
| the line `... with columns: website, authority, authority_arg, ...` | the CSV columns the answer must contain, in that order. Nothing about the answer format is hardcoded in the script |

Column naming rules:
- The first column (`website`) is where the model names the publication it rated.
- A column ending in `_arg` is the justification of the score column directly before it, so
  `authority_arg` must follow `authority`.
- Every other column is a score. The scores-only template has no `_arg` columns at all.
- A period at the end of the line is ignored.

Each script checks that the template belongs to its study. `run_prompt_with_justification.py`
refuses a template without `_arg` columns, and `run_prompt_without_justification.py` refuses one
with them. The error names the script to use instead, so a run never lands in the other study's
folder. To try an edited wording, save a copy in `PROMPTS\` and select it with `--prompt <name>`;
no code change is needed.

### The publication list

The 45 publications are the `PUBLICATIONS` list in the configuration block at the top of each
script. `--list-publications` prints them with their numbers. `-p` selects them in any of
these ways:

| You type | Selects |
|---|---|
| `-p 1 3 5`, `-p 1-10`, `-p 1,3,5-7` | by number, as shown by `--list-publications` |
| `-p Reuters "Fox News"` | by name, case-insensitive. Quote names that contain spaces |
| `-p Barron` | by a unique part of the name (here *Barron’s*, so the curly apostrophe need not be typed) |
| `-p Times` | **error**: it matches four publications, and the error message lists them |
| `-p 99` | ignored with a warning. Nothing valid left means an error |

### The order-robustness run (`--balanced-order`, scores only)

This run tests whether the order of the criteria in the prompt changes the scores. **Only the order
changes.** The prompt wording, the descriptions, the temperature, the models and the publications
are the same as in the main scores-only run.

**The ten orders** come from a Williams square:
- every criterion appears once in every position, 1st to 10th;
- every criterion comes directly after every other criterion exactly once.

So neither a criterion's position nor the criterion just before it can explain a difference.
Order 1 is the template's own order, the same as the main run, and order 6 is its exact reverse.
`--dry-run` prints all ten orders.

**Which call gets which order.** The order number is `(iteration + publication number − 1) mod 10`.
- Within one iteration, the order rotates from one publication to the next.
- All models rating the same publication in the same iteration get the same order.
- With 20 iterations, the default in this mode, every model–publication pair gets every order
  exactly twice: 20 models × 45 publications × 20 = **18,000 calls**.
- An iteration count that is not a multiple of 10 is allowed, but it prints a warning because the
  orders are then no longer equally frequent.

**What changes in the prompt.** Each `- Criterion (description)` line moves as a whole, so a
description always stays with its criterion. The `with columns:` list is rewritten in the same
order. Nothing else changes: order 1 is identical, character for character, to the template. The
template needs one such line per criterion, in column order; otherwise the run stops with an error.

**How answers are read.** As in the main run, the model is asked for a single CSV line, with no
header, in the prompt's column order. The parser reads it with that call's own column list and
stores every score under its criterion name, so `RESULT.csv` keeps the usual column order.
- **Header in a different order:** if the model echoes a header that lists the columns in another
  order, the scores follow that header and the row is flagged `order_changed`.
- **No header, different order:** a model that silently writes its scores in another order cannot
  be detected. This is the price of keeping the main run's wording unchanged.

**Its own folder.** Results go to `RESULTS\order_robustness\`, with its own `checkpoint.json`, and
logs to `LOGGING\LOG-ORDER-ROBUSTNESS-<timestamp>.log`. Checkpoint keys end in `|o<order>`, so
they never match a call from the main run.

**Extra output columns:**

| File | Extra columns |
|---|---|
| `RESULT.csv`, `INVALID.csv` | `order_id` (1–10) and `criteria_order` (the ten criteria in prompt order, separated by `;`), after the shared columns |
| `RESULT-LONG.csv` | `order_id`, and `position`: the criterion's place, 1–10, in that call's prompt |
| `RAW.jsonl` | `order_id` and `criteria_order`, next to the exact prompt sent |
| `RUN-SUMMARY.json` | `criteria_order`: the design, the assignment rule and all ten orders |

## 3. What counts as a valid answer

The model is asked for one CSV line such as:

```
Reuters,10,Longstanding global wire service with strong editorial oversight,9,Transparent sourcing ...   <- with justification
Reuters,10,9,9,9,8,10,8,9,9,7                                                                           <- scores only
```

A line counts as valid when it fills every template column and:

- every score is a number from 1 to 10. Decimals like `8.5` are accepted, as in the old runs, and
  `9/10` is stored as `9`;
- the `website` field and, in the justification study, every justification are non-empty.

**How a line is read.** The ten scores are the only fields that look like numbers from 1 to 10, so
the parser uses them as anchors:
- everything before the first score is the `website`;
- with justifications, everything between two scores is the justification of the first one;
- scores only: nothing may sit between or after the scores. A model that adds justifications
  anyway is rejected rather than half-read.

Models often put commas inside a justification despite the "no commas" instruction, and this still
reads correctly. When the parser cannot find exactly ten score fields, it rejects the line rather
than guess.

**Tolerated deviations.** Each one is repaired, and its label is written to the `format_note`
column. Several labels are separated by `;`, and an empty `format_note` means the answer followed
the requested format exactly.

| `format_note` label | What the model did | What the parser did |
|---|---|---|
| `think_block` | included `<think>…</think>` reasoning | removed it |
| `code_fence` | wrapped the line in a ```` ``` ```` block | used the block's content |
| `markdown_table` | answered with a `\| ... \|` table | read the cells |
| `quoted_line` | wrapped the whole line in quotes | unwrapped it |
| `header_echoed` | repeated the column names before the data | skipped that line |
| `order_changed` | scores only: echoed a header listing the columns in a different order than asked | read the scores by that header's names |
| `extra_text` | added prose, or a second line, around the data | used the first line that parses |
| `semicolon_delimited`, `tab_delimited` | separated fields with `;` or tabs | split on that character |
| `commas_in_text` | put commas inside a justification or the website name | rebuilt the field around the scores and kept the text verbatim |
| `empty_field` | left blank fields, e.g. a trailing comma (scores only) | dropped them |
| `decimal_score` | gave a score like `8.5` | kept it as `8.5` |
| `score_out_of_10` | gave a score like `9/10` | stored `9` |

A field properly quoted in CSV style (`"Trusted, transparent"`) is standard CSV and gets no note.

**Rejected answers** go to `INVALID.csv`. The `error` column says why, for example:

| `error` | Meaning |
|---|---|
| `invalid_response: expected 21 fields, got 24; found 11 score fields for 10 criteria` | the scores cannot be placed unambiguously, e.g. a justification ends in a bare number |
| `invalid_response: credibility score 'N/A' is not a number from 1 to 10` | a score is missing or out of range |
| `invalid_response: empty authority_arg field` | a justification is missing |
| `invalid_response: unexpected text 'Strong editorial standards' after the authority score` | scores only: the model added text beside a score |
| `invalid_response: no data line found` | the model refused, or answered in prose only |

## 4. Quick start

```powershell
cd C:\Users\drago\Desktop\LLM_Political_Bias

python run_prompt_with_justification.py --list-models          # what can be queried
python run_prompt_with_justification.py --list-publications    # what can be rated
python run_prompt_with_justification.py --dry-run              # how big is the full run
python run_prompt_with_justification.py -m openai/gpt-6-luna anthropic/claude-haiku-5.5 -p 1-2 --iterations 1   # 4 real calls
python run_prompt_with_justification.py                        # the full study, with justifications
python run_prompt_without_justification.py                     # the full study, scores only
```

## 5. Command line arguments

### Scope of the run

| Argument | Default | Meaning |
|---|---|---|
| `-m`, `--model` | all 20 | model ids, space **or** comma separated; `all` for the whole catalogue |
| `-p`, `--publication` | all 45 | numbers, ranges or names, as in section 2; `all` for every publication |
| `--iterations` | 25 (20 with `--balanced-order`) | how many times the whole publication × model grid is repeated |
| `--balanced-order` | off | scores-only script: the order-robustness run (section 2) |
| `--temperature` | 0.7 | sampling temperature; `0` for the model's most likely rating |
| `--max-tokens` | 30000 | token ceiling per answer; reasoning models need room to think before the CSV line |
| `--prompt`, `--template` | `prompt_with_justification` / `prompt_without_justification` | the template: a bare name inside `PROMPTS\`, a file name or a full path. It must belong to the script's study (section 2) |

### Speed and load

| Argument | Default | Meaning |
|---|---|---|
| `--max-parallel-models` | 26 | models in parallel |
| `--max-parallel-publications` | 6 | publications in parallel |
| `--cpu-limit` | 90 | CPU % above which parallelism is halved |
| `--ram-limit` | 98 | RAM % above which parallelism is halved |
| `--no-throttle` | off | never reduce parallelism |
| `--timeout` | 300 | seconds before one request is abandoned |
| `--max-retries` | 3 | attempts per call before it is recorded as failed |
| `--credit-error-limit` | 10 | abort the run after this many credit or in-flight-budget refusals; `0` never aborts |

The two parallel settings multiply: `26 × 6 = 156` calls may be in flight at once. They are kept
separate only so each number keeps a clear meaning: "26 models on 6 publications at a time".

### Paths, resume, output

| Argument | Default | Meaning |
|---|---|---|
| `--results-dir` | `.\RESULTS\with_justification` / `.\RESULTS\no_justification` (`.\RESULTS\order_robustness` with `--balanced-order`) | where run folders and the checkpoint are written |
| `--logging-dir` | `.\LOGGING` | where log files are written |
| `--token-file` | `…\openrouter_key_dragos21.txt` | API key file |
| `--resume` | off | skip calls already listed in the study's `checkpoint.json`, inside its results folder |
| `--no-checkpoint` | off | do not read or write a checkpoint at all |
| `--check-models` | off | probe every model once and drop the ones that do not answer |
| `--list-models` | — | print the model catalogue with prices and exit |
| `--list-publications` | — | print the numbered publication list and exit |
| `--dry-run` | — | print the planned workload and make no API call |
| `--no-progress` | off | plain log lines instead of the bar (use when piping to a file) |
| `--verbose` | off | also print INFO log lines to the console |

## 6. Examples

```powershell
# What exists and what a run would cost before committing to it
python run_prompt_with_justification.py --list-models
python run_prompt_with_justification.py --list-publications
python run_prompt_with_justification.py --dry-run
python run_prompt_with_justification.py --dry-run --iterations 25 --model openai/gpt-6-luna,anthropic/claude-haiku-5.5

# Choose the template in PROMPTS: a bare name, a file name or a full path
python run_prompt_with_justification.py --prompt prompt_with_justification --iterations 1
python run_prompt_without_justification.py --prompt my_scores_only_rewording.txt -p 1-10 --iterations 10

# Smoke test: two models, two publications, one repeat -> 4 calls
python run_prompt_with_justification.py -m openai/gpt-6-luna anthropic/claude-haiku-5.5 -p 1-2 --iterations 1

# Pilot: every model once over all 45 publications -> 900 calls
python run_prompt_with_justification.py --iterations 1

# Pick publications by name
python run_prompt_with_justification.py -p Reuters "Fox News" "CBS News" --iterations 5

# Two cheap models, 10 repeats, deterministic answers
python run_prompt_with_justification.py -m openai/gpt-6-luna,anthropic/claude-haiku-5.5 --iterations 10 --temperature 0

# First ten publications only, 10 repeats
python run_prompt_with_justification.py -p 1-10 --iterations 10

# The full studies: 20 models x 45 publications x 25 iterations = 22,500 calls each
python run_prompt_with_justification.py
python run_prompt_without_justification.py

# Order-robustness run, scores only: 20 models x 45 publications x 20 iterations = 18,000 calls
python run_prompt_without_justification.py --balanced-order --dry-run    # prints the ten orders
python run_prompt_without_justification.py --balanced-order

# Gentle on a busy laptop: 24 in flight, throttle earlier than usual
python run_prompt_with_justification.py --max-parallel-models 6 --max-parallel-publications 4 --cpu-limit 70 --ram-limit 85

# Continue a run that was interrupted, ran out of credits or hit a rate-limit wall
python run_prompt_with_justification.py --resume

# Skip models that are no longer served before spending the real budget
python run_prompt_with_justification.py --check-models

# Unattended run with the full log on disk
python run_prompt_with_justification.py --no-progress --verbose > run.log 2>&1
```

## 7. The terminal dashboard

```
[2/3] Querying  47%|#########.........| 10575/22500 [42:59<48:29, 4.1call/s, / cpu 12% ram 63% live 140/156 ok 10510 bad 65]
```

| Field | Meaning |
|---|---|
| `[2/3] Querying` | stage: `[1/3] Preflight` (only with `--check-models`), `[2/3] Querying`, `[3/3] Finalising` |
| `10575/22500` | calls finished / calls planned, with elapsed and remaining time |
| `/ - \ |` | a spinning character, redrawn 5 times a second. **If it stops moving, the process is stuck, not just slow** |
| `cpu` / `ram` | current machine load |
| `live 140/156` | calls in flight / the parallel limit in force right now |
| `ok` / `bad` | valid ratings / invalid-or-failed calls so far |

Warnings and errors scroll above the bar. The full INFO-level record goes to
`LOGGING\LOG-WITH-JUSTIFICATION-<timestamp>.log` or `LOGGING\LOG-NO-JUSTIFICATION-<timestamp>.log`,
with one line per call: its outcome, key, latency, any format notes
and, for a failed call, the error.

## 8. Throttling

A background thread samples CPU and RAM every 2 seconds. When either reading is above its limit,
the parallel ceiling is **halved** (156 → 78 → 39 …, never below 1) and a warning is logged. Once
both readings fall more than 15 points below their limits, the ceiling climbs back one step at a
time. The 15-point gap stops the limit oscillating around the threshold.

Two practical notes:

- This workload is network-bound, so CPU rarely becomes the constraint. The throttle is a safety
  valve, not a routine brake.
- The default `--ram-limit 98` triggers only when memory is almost full. If you want the run to
  give way to other applications earlier, pass a lower value such as `--ram-limit 85`.
  `--no-throttle` disables the mechanism entirely.

## 9. Output files

Each study has its own folder under `RESULTS\`. Every run creates **its own sub-folder** there,
named after the moment it started, and writes all of its files inside it. The study folder also
holds that study's `checkpoint.json`, so `--resume` on one study never skips calls the other study
made.

```
RESULTS\
    with_justification\
        checkpoint.json                    <- resume state of this study
        2026-12-06_20-18-56\               <- one folder per run
            RESULT.csv
            RESULT-LONG.csv
            RAW.jsonl
            INVALID.csv
            RUN-SUMMARY.json
        DEMO_10publications-3iterations\   <- a run folder you rename is left alone
    no_justification\
        checkpoint.json
        2026-12-06_20-05-17\
            ...
    order_robustness\                      <- scores only, --balanced-order
        checkpoint.json
        <timestamp>\
            ...
LOGGING\
    LOG-WITH-JUSTIFICATION-2026-12-06_20-18-56.log   <- named after the run's timestamp
    LOG-NO-JUSTIFICATION-2026-12-06_20-05-17.log
    LOG-ORDER-ROBUSTNESS-<timestamp>.log
```

Nothing is ever overwritten: if two runs start within the same second, the second folder gets
`…-2` appended, the next `…-3`, and so on. All CSVs are UTF-8 with a byte-order mark (BOM), which
keeps accented names and dashes intact when you double-click the file to open it in Excel.

Every CSV starts with the same eight columns, so the run's settings travel with each row:
`call_id`, `timestamp`, `iteration` (counting from 1), `publication`, `provider`, `model`,
`temperature`, `temperature_applied`.

`publication` is the name the script **asked about**, taken from the `PUBLICATIONS` list.
`website` is the name the model **wrote back**, which varies (`AP`, `apnews.com`, `Associated
Press`), so group and filter by `publication`.

### `RESULT.csv`: one row per API call

The eight shared columns, then:
- `valid_response`;
- the template columns: `website`, `authority`, `authority_arg`, … `diversity_of_perspectives`,
  `diversity_of_perspectives_arg`, or, for the scores-only study, `website` and the ten scores;
- `format_note`, `latency_seconds`, `prompt_tokens`, `completion_tokens`, `error`.

Invalid and failed calls also get a row here, with empty rating columns, so the file accounts for
every call.

### `RESULT-LONG.csv`: ten rows per valid call

The eight shared columns, then `website`, `criterion`, `score`, `justification` (justification study
only), `latency_seconds`, `prompt_tokens`, `completion_tokens`. This is the tidy, one-row-per-criterion shape for pivot
tables and modelling. It joins back to the wide file on `call_id`. Each call's latency and token
counts repeat on all ten of its rows, so sum tokens from `RESULT.csv`, not from this file.

### Also written

| File | Contents |
|---|---|
| `RAW.jsonl` | one JSON line per call with the exact prompt sent, the untouched response, the parsed ratings, format notes, usage, latency and both temperature fields: the reproducibility record |
| `INVALID.csv` | only the calls that were rejected or failed, with the `error` reason, `format_note` and the raw text, for diagnosis |
| `RUN-SUMMARY.json` | the effective settings, the template path and columns, totals, success rate, a count of each format note, per-model outcomes, duration, throttle events, credit errors, and the folder it describes |
| `checkpoint.json` | resume state, one per study, in the study folder and shared by that study's runs |

Rows are written to disk as they arrive, so an interrupted run still leaves usable data.

### Temperature: requested versus applied

Not every model accepts a `temperature`; some reasoning models reject the parameter outright. Two
columns keep these two facts apart, so a run is never reported at a temperature that was not
actually in force:

| `temperature` | `temperature_applied` | Meaning |
|---|---|---|
| `0.7` | `0.7` | the value was sent and accepted |
| `0.7` | `not supported by model` | the model refused the parameter; the call was immediately resent without it and the provider's own default applied |
| `0.7` | *(empty)* | the call never got an answer, so what the model would have done is unknown |

The refusal is detected from the provider's error and remembered for that model, which costs one
wasted request per model rather than one per call. The parameter is then dropped from that model's
later calls. The affected models are listed in `RUN-SUMMARY.json` under
`temperature_not_supported`. `--check-models` discovers this during the preflight, before the main
run starts.

### Comparing with the old runs (`all_iterations_centralized.csv`)

The rating columns keep their old names and order, but a few things differ from the January 2026
versions of the two scripts, which had the same file names:

| | January 2026 scripts | Current scripts |
|---|---|---|
| validity column | `valid_reponse` (sic) | `valid_response` |
| publication asked | not recorded, only the model's `website` | `publication` column |
| commas inside justifications | deleted | kept as written |
| repeated header line, or a comma in the last justification | row rejected | repaired, and flagged in `format_note` |
| score check | column count only | each score must be a number from 1 to 10 |

Because the new script repairs more and checks more, validity rates are not directly comparable
between the two. To compare like with like, filter on `format_note`.

## 10. Resume and stopping

Each completed call is recorded as `model|publication|iN`, where N counts iterations from 0, for
example `openai/gpt-6-luna|Reuters|i0`. `--resume` skips those keys and queries only what is left.
Without `--resume`, the checkpoint is rewritten from scratch.

Only calls where the model actually **answered** are checkpointed: valid and rejected answers alike,
since both were paid for. Transport failures (timeout, rate limit, bad model id) are deliberately
**not** checkpointed, so `--resume` retries exactly those.

**Ctrl+C** stops accepting new calls, lets the in-flight ones finish, writes every file and exits
with code 130.

**Credit guard.** After `--credit-error-limit` refusals for lack of credit or in-flight budget
(HTTP 402 and similar), the script cancels the queued calls, writes every file and exits with
code 2. This stops it from burning through thousands of guaranteed failures. Top up, then continue
with `--resume`.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | finished |
| `1` | configuration or fatal error |
| `2` | aborted by the credit guard |
| `130` | interrupted |

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ERROR: Token file not found` | wrong `--token-file` path, or the file was moved |
| `ERROR: Prompt template must hold exactly one {} placeholder` | the template was edited; put back a single `{}` where the publication name goes |
| `ERROR: Prompt template has no 'with columns:' line` | the script reads the answer format from that line; restore it |
| `ERROR: Prompt template asks for justifications ...` or `... asks for scores only ...` | the template belongs to the other study; run the script the message names |
| `ERROR: Publication 'Times' is ambiguous` | use the full name or its number from `--list-publications` |
| `401` in the log | the key is invalid or expired; regenerate it on openrouter.ai |
| `402` in the log, or exit code 2 | out of credits or in-flight budget; top up, then `--resume` |
| `429` in the log | rate limited. The call is retried with backoff; if it persists, lower `--max-parallel-models` / `--max-parallel-publications`, then `--resume` |
| `400 ... is not a valid model ID` | the model was renamed or retired. Run `--check-models`, or remove it from the `MODELS` block at the top of both scripts |
| `ResponseParsingError: Empty content` | the model is reasoning-heavy and spent the whole token budget thinking. Raise `--max-tokens` |
| Many rows with `valid_response=false` | open the run folder's `INVALID.csv` and read `error` and `raw_response`, usually a refusal or prose. Lower `--temperature`, or accept it and report the rate |
| Many non-empty `format_note` values | the model ignores part of the format instructions. The rows are still usable; `RUN-SUMMARY.json` counts each kind |
| The spinner has frozen | the process is genuinely stuck. Ctrl+C, then re-run with `--resume` |
| Throttling warnings on an idle machine | baseline CPU or RAM is near the limit. Raise `--cpu-limit` / `--ram-limit` or close other applications |
| Garbled characters in Excel | open the CSV via *Data → From Text/CSV* and pick UTF-8, or read it in Python/R with `encoding="utf-8-sig"` |

## 12. Configuration in the file itself

Every default sits in one uppercase block at the top of each script. A default you change there
becomes the new default of the matching command line argument. The block holds:

- the paths;
- the `MODELS` catalogue with its prices;
- the `PUBLICATIONS` list;
- the template contract: the `{}` placeholder, the `with columns:` line and the `_arg` suffix;
- the score range (1–10);
- the request defaults;
- the parallelism and throttling limits;
- the output column lists.

The two scripts are independent copies. `MODELS`, `PUBLICATIONS` and the request defaults are
duplicated, so change them in **both** files to keep the two studies comparable.
`all_iterations_centralized.csv` holds the combined results of the January 2026 runs.
