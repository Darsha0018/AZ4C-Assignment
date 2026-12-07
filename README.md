# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

Open PowerShell in the project folder and run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py data\generate.py --me your.email@example.com
py -m pip install -r requirements.txt
$env:RAG_MODE = "rules"
py -m pytest
```

Replace `your.email@example.com` with the email address that received your invitation. Run the generator once to
create your own `data\handbook.md` and `data\sample_qa.json`; each student's handbook has different numbers. If
PowerShell blocks virtual-environment activation, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

The tests run in offline `rules` mode, which requires no model or API key. To use LLM-powered RAG with a free local
Ollama model, install and start Ollama, then run:

```powershell
ollama pull llama3.2
$env:RAG_MODE = "llm"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "llama3.2"
py -m assistant
```

For repeat runs, copy `.env.example` to `.env` and edit the settings there. The assistant loads `.env` automatically,
so you can then launch it with `py -m assistant`. The `.env` file is git-ignored, but stores API keys as plain text;
keep it private and do not commit or share it.

For Azure OpenAI, set `RAG_MODE` to `llm` and set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in the current
PowerShell session before running `py -m assistant`. Do not put an API key in source code or commit it. The CLI
prints whether it started in `LLM RAG` or `offline extractive` mode. With no explicit model settings, the assistant
uses the offline retriever; a configured model/network/response error is shown rather than silently falling back.

For Groq chat with local Ollama embeddings, install and start Ollama, then run `ollama pull embeddinggemma`.
Set `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL` to a chat model available to your account, and
`LLM_API_KEY` to your Groq key. In `.env`, set `RAG_MODE=llm`, `LLM_EMBEDDING_PROVIDER=ollama`,
`LLM_EMBEDDING_BASE_URL=http://localhost:11434`, and `LLM_EMBEDDING_MODEL=embeddinggemma`. Leave
`LLM_EMBEDDING_API_KEY` empty; local Ollama does not require one. The assistant uses Groq for generation and Ollama
for local vectors.

Other embedding services can be used by leaving `LLM_EMBEDDING_PROVIDER=openai-compatible` and setting their
OpenAI-compatible `/embeddings` URL, model, and API key.

At the prompt, ask a question, check the returned section, and type `exit` or `quit` to stop.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

Run the assistant from this folder with `py -m assistant`. Set `RAG_MODE` to `llm` and configure an OpenAI-compatible
model endpoint to run LLM-powered RAG; set `RAG_MODE` to `rules` to use the offline extractive implementation.
Both modes read `data\handbook.md`, cite a numbered section, and refuse unsupported questions. Set `RAG_MODE` to
`rules` before running `py -m pytest` so tests do not require a live model.

The hardest part was retrieving the right numbered section without inventing policy facts. Retrieval is section-based
and keyword/IDF scored; in RAG mode, the top relevant sections are sent to the model with instructions to answer only
from that context. The response is parsed and its section citation must match a retrieved section. The superseded
appendix is excluded, and clear multi-part questions retrieve context for each part.

For a general question about yearly paid leave, the assistant summarizes the regular casual, earned, and sick-leave
balances from their handbook sections rather than confusing them with leave without pay.

With more time, I would expand the evaluation set, evaluate the LLM mode with the target model and difficult
paraphrases, validate factual claims against retrieved passages, and compare keyword retrieval with hybrid
keyword/vector retrieval.

AI-use note: I used Copilot to help inspect the starter, implement and refine retrieval, add tests, and draft
documentation. I ran the tests and reviewed the resulting behavior; I will explain the implementation and its
limitations in the demo.
