# Job Ad Field Extractor

**Turn an Arabic or English job ad into five structured fields you can check against the original text.** This is a rule-based extractor, not a trained model or an LLM. The demo runs Python in your browser with Pyodide (WebAssembly), without an extraction server, accounts, or API keys.

[Try the live demo](https://abdulmunemmedhat-jd-field-extractor.static.hf.space/) · [View the Hugging Face Space](https://huggingface.co/spaces/abdulmunemmedhat/jd-field-extractor)

## What it extracts

| Field | Example |
| --- | --- |
| Job title | Senior Data Analyst |
| Years of experience | 4+ years |
| Education level | Bachelor's degree |
| Education field | Computer Science |
| Work mode | Remote, on-site, or hybrid |

Paste the full ad or click a built-in Arabic or English example. The result cards show normalized values. The original ad stays in view with color-coded excerpts from the source. Click a card to jump to its excerpt. If a rule finds no supported value, the card shows **Not stated** (`غير مذكور`). The demo can also copy the five results and their excerpts as plain text.

![Arabic example with five result cards and evidence highlighted directly in the right-to-left job ad](arabic-results.png)

<details>
<summary>View the English example</summary>

![English example with five result cards and evidence highlighted in the left-to-right job ad](english-results.png)

</details>

The interface is Arabic and supports left-to-right source text for English ads. Skills are in a separate **experimental** panel. Keep a human reviewer in the loop for any decisions based on the output.

## How it works

1. The static page loads Pyodide from a CDN and fetches the Python files and skills dictionary. The first load takes longer; later loads can reuse browser-cached assets.
2. `app.py` passes the ad text to `extractor.py`. For title detection, it may also pass the first nonempty line if it resembles a short job headline.
3. The Python extractor uses text normalization, pattern matching, and rules to select values and track character offsets. Skills use a separate dictionary-based matching path. The page renders the returned source spans and handles card navigation and bidirectional layout.

The pasted text stays in the browser during analysis. The demo does not send ad text over the network or store it in a database. There is no analytics code in the app; the browser still makes network requests to fetch the page and runtime assets.

## Run locally

From the project directory, serve the static files over localhost:

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Visit `http://localhost:8000/`. No Python packages are required for this setup. Keep an internet connection for the Pyodide CDN on first load; opening `index.html` as a `file://` URL is not supported.

| File | Role |
| --- | --- |
| `index.html` | Static browser entry point, runtime loader, and UI interactions |
| `app.py` | Input handling and HTML rendering, reused in-browser through a small Gradio shim |
| `extractor.py` | Standard-library Python field extraction rules |
| `skills-dict.json` | Merged 14,039-entry vocabulary for experimental skills matching |
| `EVALUATION.md` | Reported results, scoring caveats, and artifact hashes |
| `THIRD_PARTY.md` | Dictionary provenance, required attribution, and license scope |

## Evaluation and limits

The project reports **0.857 F1** across the five fields on pasted text alone, on a small held-out set of 20 ads (100 ad-field cases). Supplying a separate title to the evaluation harness raised that score to **0.868** on the same set. Half of the ads came from one source, and reference labels were created by an AI annotator without human review. Do not read these figures as a production accuracy guarantee. The [evaluation notes](EVALUATION.md) explain the setup and report the results by field.

- Rules miss wording they do not cover. For example, some spelled-out Arabic experience ranges are missed, and an employer's experience can be hard to separate from the candidate's required experience.
- Skill matching is experimental: **0.376 F1** and **0.305 precision** on the same held-out set. It can miss skills and mistake ordinary phrases for skills. Do not use it for screening decisions.
- The browser demo accepts up to the first 20,000 characters and asks for the full ad rather than accepting very short snippets.

## Licensing and attribution

The original application code in this revision is offered under the [PolyForm Noncommercial License 1.0.0](LICENSE). This does not change the terms of earlier releases. `skills-dict.json` is not covered by the code license; see the [third-party notices](THIRD_PARTY.md) for its source terms.

This service uses the ESCO classification of the European Commission. The skills vocabulary includes an abridged and modified adaptation of ESCO.
