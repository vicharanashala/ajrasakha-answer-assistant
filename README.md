# Anvaya

Connecting Knowledge. Creating Answers.

Anvaya is a tool for AjraSakha authors. The author types a farmer's question; the tool finds the pages of the state
Package of Practices (PoP) books that answer it, plus central documents (ICAR and others), and drafts an
answer in the team's SOP answer format with every point cited to a book and page. The author can open each
cited page (the quoted lines are highlighted), remove or add sources, change the answer format, and redraft.

## How it works

1. **Research agent** (`agent.py`). An AI model works through the books with tools: list the state's books
   for the crop, read a book's contents page, search (keyword + meaning), open and read pages, translate
   farmer words with the local-names glossary, and search the central documents. It returns the cited pages,
   each with a quote, marked as answering the question or as background only.
2. **Answer writer** (`agent.py`). The model picks the SOP answer format (from `data/answer_sop.json`, built
   from the SOP benchmarking workbook), writes the answer from the cited pages only, under the SOP headings,
   with `[n]` citations. Missing values are left as `{fill: ...}` for the author.
3. **Web page** (`web/index.html`, served by `api.py`). Question in, answer and sources out, page images on
   the right.

Search runs locally: SQLite full-text search plus bge-m3 embeddings, merged by rank. Only the question and
the page text the agent reads go to the AI model.

| File | What it does |
|---|---|
| `src/authortool/agent.py` | Research agent, SOP format choice, answer writing and heading check |
| `src/authortool/api.py` | Web server and API (`/api/ask/stream`, `/api/draft`, page images) |
| `src/authortool/retrieve.py`, `search.py` | Keyword + meaning search |
| `src/authortool/store.py`, `parse.py`, `library.py`, `catalog.py` | Library database, PDF parsing, building the library from the PoP catalog |
| `src/authortool/answer_sop.py` | Reads the SOP workbook into `data/answer_sop.json` |
| `src/authortool/local_names.py` | Farmer local names to technical names (`data/local_names.json`) |
| `src/authortool/web/index.html` | The author's screen |

## Setup

Python 3.11 or newer.

```
pip install -e ".[agent,models]"
```

Settings, all from environment variables (never put keys in files):

| Variable | Meaning |
|---|---|
| `MINIMAX_API_KEY` | Key for the AI model (MiniMax, Anthropic-compatible API) |
| `AUTHORTOOL_DB` | Path of the library database (default `data/authortool.sqlite3`) |
| `AGENT_MODEL`, `AGENT_BASE_URL` | Model and endpoint (default `MiniMax-M3.1-Flash`, `https://api.minimax.io/anthropic`) |
| `AGENT_EFFORT`, `AGENT_DRAFT_EFFORT` | Thinking effort for the research agent (`medium`) and the answer writer (`low`) |
| `AUTHORTOOL_PASSWORD` | If set, the browser asks for this password (any user name) before showing the tool |
| `AUTHORTOOL_POP_BASE_URL`, `AUTHORTOOL_POP_SERVICE_KEY` | PoP dashboard API, only needed to build the library |

The library database (books, page text and search index) is not in this repository. Copy an existing one, or
build it:

```
python -m authortool build-library --registry "POP Registery.xlsx"
python -m authortool index-vectors
```

`index-vectors` needs the bge-m3 model (about 2 GB, downloaded once into the Hugging Face cache) and takes
hours on a CPU; it resumes where it stopped. Without it, search uses keywords only.

## Run

```
python -m uvicorn authortool.api:app --host 127.0.0.1 --port 8100
```

On Windows, `serve.ps1` sets the environment and starts the same server. Open http://127.0.0.1:8100.

Set `AUTHORTOOL_PASSWORD` before exposing the server beyond your own machine: without it anyone who can open the page
can run questions on the model key.
