# Paper to Playground

An LLM agent that turns a research paper concept and a short learning brief into a single offline HTML page where a student changes the inputs of the mechanism and watches the result. The model writes the science (a JSON spec and one pure JavaScript `compute()` function); Python executes that code in embedded V8, checks it against the brief, sends failures back for targeted repair, and only then renders the page.

Built for the EECE 503P hackathon at AUB (October 2026, team of three: Ahmad Karnib, Mohamad Nasrallah, Hasan Nasrallah). This repository is my own implementation of the brief. The team's other implementation, the `paper2play` package written mostly by Mohamad Nasrallah, is in [Hackathon-EECE503P](https://github.com/Ahmad860187/Hackathon-EECE503P).

Example: [`examples/attention_out/index.html`](examples/attention_out/index.html) is a generated page for scaled dot-product attention (Vaswani et al. 2017, Section 3.2.1), and `trace.jsonl` next to it is the full log of that run. Download the HTML and open it locally; it needs no network.

## How it works

```mermaid
flowchart TD
    A["case.json<br/>source_url, focus, audience"] --> B["Understand<br/>pull 'check that ...' sentences out of the brief"]
    B --> C["Generate<br/>1 LLM call: JSON spec + compute()"]
    C --> D{"Validate in V8<br/>defaults, presets, tests, edges, 24 random states"}
    D -->|soft issues| E["Deterministic fixes<br/>no LLM"]
    E --> D
    D -->|real errors| F["Targeted repair<br/>failing checks + actual values"]
    F --> D
    F -.->|still wrong| G["Fresh draft B<br/>keep the better candidate"]
    G --> D
    D -->|clean| H["Review<br/>prose vs computed values"]
    H --> I["Render<br/>template + MathML + filled numbers"]
    I --> J["out/index.html<br/>out/trace.jsonl"]
```

1. **Understand.** `extract_requirements()` splits the `focus` field into requirements and explicit checks ("check that four equally likely outcomes give two bits"). Each explicit check must come back as an executable test.
2. **Generate (one call).** The model returns a `<spec>` JSON block and a `<compute>` block. The spec has a plan with a requirement-to-view coverage map, teaching text with LaTeX, symbols, typed controls, readouts, views, invariants, brief-derived tests and two guided explorations made of one-click steps, each with a boolean assertion. The model never writes HTML or CSS. Prompts are in `prompts.py`.
3. **Numbers in prose come from the code.** The model writes `{{out.H}}` or `{{2:out.H}}` (exploration step 2) instead of typing a value, and the renderer fills in what `compute()` actually returns at that setting. This removes a common failure where the text and the interactive model disagree.
4. **Validate, no LLM.** `validate()` runs `compute` in embedded V8 (`mini-racer`, with Node.js as a fallback) at the defaults, every exploration step, every test state, the edge values of every control (min, max, zeros, one-hot, resized vectors and matrices) and 24 seeded random states. It checks for exceptions and NaN, brief-derived tests, exploration claims (step 2 can compare with step 1 through `prev`, e.g. `prev.H < out.H`), invariants, that every control changes the output, view data shapes, that every `{{...}}` placeholder evaluates, that the LaTeX parses, and that the page loads nothing external.
5. **Revise.** Low-value problems (display-only controls, malformed optional views, invariants that only hold conditionally) are fixed in Python. Real failures go back to the model with the failing checks, the values the code actually produced and only the relevant spec keys. A patch is accepted only if a severity-weighted error score (`badness()`) does not rise. If a correctness failure survives, an independent second draft is generated and the better of the two is kept, because repairs tend to stay anchored to a wrong formula. A check that still fails is shown on the page as failing, not hidden.
6. **Review.** One short call shows the model its own prose next to a table of the outputs at the defaults and at every exploration step, with each placeholder annotated with the value it will render. It may only rewrite sentences that contradict the numbers, wrong causal explanations, overreaching paper attributions or undefined jargon. The patch is re-validated and rejected if anything gets worse.
7. **Render.** Python escapes all prose, converts LaTeX to MathML (`latex2mathml`), drops section or equation numbers the brief does not state (a guard against invented citations), and injects the spec and code into `templates/page.html`. The template (vanilla JS and SVG) draws bars, line, heatmap, 2-D plane, graph, pipeline and table views, accessible sliders, toggles, selects and editable vectors and matrices, live intermediate values, live invariant marks and re-runnable built-in checks.

**Budget.** At most 6 requests, completion tokens capped at 30k minus a 300-token margin, and a 540 s internal deadline. Reasoning is disabled and requests ask OpenRouter for `provider.sort = "throughput"`. If the API reports no usage, tokens are estimated conservatively so the cap is never under-counted.

**Trace.** `out/trace.jsonl` has one JSON event per line (`t`, `stage`, `action`, `result`). LLM calls log prompt, completion and reasoning tokens, elapsed time, the OpenRouter generation ID and provider. The plan, every check result, deterministic fixes, accepted and rejected repairs, regeneration decisions, filled numbers and a final summary are logged too. The API key is redacted and hidden reasoning is never logged.

## Results

From the committed example run (`examples/attention_out/trace.jsonl`, model `deepseek/deepseek-v4.1-flash`):

- The first draft failed validation with 2 errors: an exploration step asserted `out.A[0][0] > 0.9`, which was false at its preset (the scaled score was only about 2.12, so the softmax weight stayed below 0.9), and a heatmap view pointed at an output key that `compute()` never returned.
- One targeted repair changed the views and explorations and brought the errors to 0. The review pass then corrected the exploration prose against the computed values, and 3 numbers in the text were filled from `compute()`.
- Total: 3 requests, 7,351 prompt and 5,451 completion tokens (12,802 total), 19.8 s, 0 unresolved errors.

During development I ran the 16 briefs in `tests/cases/` and the two public examples repeatedly. On the public examples a typical run used 2 to 3 calls, 10k to 14k tokens and 15 to 25 s; hard cases that needed a fresh draft used up to about 57k tokens and 2 minutes. Over 130 test runs, the highest completion-token use was 29.7k against the 30k cap. These runs are in the gitignored `runs/` folder, so the numbers are reported here rather than reproducible from the repository.

## Running it locally

Python 3.11. Needs an [OpenRouter](https://openrouter.ai) key.

```bash
python -m pip install -r requirements.txt
export OPENROUTER_API_KEY=...          # or put it in .env, see .env.example
python agent.py --input examples/case_attention.json --output out --model deepseek/deepseek-v4.1-flash
```

`case.json` holds three strings: `source_url`, `focus` and `audience` (if the audience is missing, engineering undergraduates are assumed and the page says so). Exit codes: 0 when the page was generated and its mandatory checks pass, 3 when a usable page was written but a mandatory check is still failing (and the page shows it), 1 when generation failed (a fallback page and the trace are still written), 2 for a missing key or unreadable input.

Optional browser front end (standard library only, runs `agent.py` unchanged in a subprocess, shows live progress and the finished page with its checks, calls, tokens and time):

```bash
python webui.py                        # opens http://127.0.0.1:8800/
```

Run many cases in parallel and summarise their traces:

```bash
python tools/run_cases.py TAG tests/cases/*.json examples/case_*.json
```

## Project structure

```
agent.py              the whole pipeline: OpenRouter client, parsing and JSON repair, spec normalisation,
                      V8 validation, repair loop, review, rendering, trace
prompts.py            generation, repair and review prompts (generic, nothing paper-specific)
templates/page.html   the page template and renderer
CONTRACT.md           data contract between the generator and the template
webui.py              optional local web front end
tools/run_cases.py    parallel batch runner
tests/cases/          16 development briefs (Bitcoin, Adam, PageRank, LoRA, Kalman, BLEU, ...)
examples/             the two public example briefs and one generated page with its trace
```

## Team and my role

The hackathon team was Ahmad Karnib, Mohamad Nasrallah ([@MohamadNasrallah](https://github.com/MohamadNasrallah)) and Hasan Nasrallah. All commits in this repository are mine: the generator, the V8 validation and repair loop, the review pass, the template and the web UI. The team's `paper2play` implementation in [Hackathon-EECE503P](https://github.com/Ahmad860187/Hackathon-EECE503P) takes a different route (the model also writes the render code against a fixed visual kit, checks run in QuickJS) and has the larger evaluation set.

## Credits

[latex2mathml](https://github.com/roniemartinez/latex2mathml) (MIT), [mini-racer](https://github.com/bpcreech/PyMiniRacer) (ISC) for embedded V8, [json-repair](https://github.com/mangiucugna/json_repair) (MIT) as a last resort for malformed model JSON, and [requests](https://requests.readthedocs.io/) (Apache-2.0) with its pinned dependencies.
