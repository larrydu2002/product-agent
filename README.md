# Product Listing Agent — a tool-use agent built from scratch

A small but complete **agentic AI system**: given a sparse product entry (just a name), an LLM autonomously decides which tools to call, in what order, to research and complete a full product listing — then verifies its own work.

Built solo in Python on the Anthropic API, **without any agent framework** (no LangChain, no LangGraph). The tool-use loop is hand-written, so every decision point is visible and explainable.

> I built this to understand agent architecture at the level where I can defend every line — not to ship a product. The value is in the design, not the size.

---

## What makes it *agentic* (and not a pipeline)

This is the whole point of the project, so it's worth being precise.

The dividing line between an **agent** and a **pipeline** is *who decides what happens next*:

- **Pipeline** — the developer's code decides the control flow. Step order is fixed in code; the model only makes judgements *inside* each step.
- **Agent** — the *model* decides the control flow. Given a goal and a set of tools, the model itself chooses which tool to call next, how many times to loop, and when it's done.

In this project, **my code never decides which tool to call**. The loop only does two things: execute the tool the model named, and hand the result back. Which tool, what order, how many rounds, when to stop — all decided by the model.

```
control flow in a pipeline:   my code  ──►  step 1 ──► step 2 ──► step 3
control flow in this agent:    model  ──►  ? ──►  ? ──►  ?   (model picks each step)
```

---

## A real run

Input: `Complete this product listing: {'name': 'Oak dining table'}`

The model autonomously walked this path — **the order is not hard-coded anywhere**:

```
1. get_product_specs        → "oak dining table, black, 1m x 1m, 30kg"
   (only had a name, so it fetched the factual specs first)

2. estimate_missing_fields  → "missing: color, material"
   (compared the bare description against the specs to find gaps)

3. generate_description     → "color = black; material = oak"
   (filled the gaps)

4. check_completeness       → "complete"
   (verified the assembled listing against the specs before finishing)

→ done: a complete, verified product listing
```

### The detail that proves it's reasoning, not just sequencing

Look at the input the model passed to `check_completeness`:

```
product_description: "Oak dining table. Color: black. Material: oak.
                      Top dimension: 1m x 1m. Weight: 30kg."
```

**No tool returned that complete sentence.** `generate_description` only returned the fragment `"color = black; material = oak"`. The model *itself* assembled the original name, the fetched specs, and the generated fields into a coherent final description before passing it on to be checked.

The model isn't mechanically firing tools in sequence — it's **integrating information across steps and deciding what to pass where**. The tools are its hands; the reasoning and the control flow are its own.

---

## Architecture

Four pieces, intentionally simple so the agent loop stays the star:

| Piece | Role |
|-------|------|
| **Tool schemas** | JSON descriptions the model reads to decide *which* tool fits and *when*. The model only ever sees these. |
| **Tool functions** | Plain Python functions that actually execute. They take input, return a result — they never decide anything. |
| **`execute_tool` dispatcher** | Maps the tool name the model chose to the real Python function, passes the arguments, returns the result. |
| **The loop** | Sends the conversation to the model; if the model wants a tool (`stop_reason == "tool_use"`), executes it and feeds the result back; if the model is done (`stop_reason == "end_turn"`), stops. |

The key design principle throughout: **the model is the brain, the tools are the hands.** Tools don't call other tools and don't make decisions — all results flow back through the model, which decides what to do with them next. (Getting this separation right was the hard part, and it's where a pipeline mindset has to be unlearned.)

### The loop, in essence

```python
while True:
    response = client.messages.create(model=..., tools=tools, messages=messages)

    if response.stop_reason == "end_turn":
        break                                  # the MODEL decided it's done

    if response.stop_reason == "tool_use":
        messages.append({"role": "assistant", "content": response.content})
        for block in response.content:
            if block.type == "tool_use":
                result = execute_tool(block.name, block.input)   # I only EXECUTE
                messages.append({                                 # ...and hand back
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    }],
                })
```

Whether the loop runs again is governed by the model's `stop_reason`, not by my code. My code serves; the model steers.

---

## Pipeline vs. agent — a deliberate contrast with my other work

I also built [**Strata Manager**](#), a case-management system that processes emails into structured legal case files. Strata is a **controlled multi-stage pipeline**: classification → summarisation → legal research → letter drafting, where *I* define the order in code and the model makes judgements inside each stage.

This project is the other side of that line: an **agent**, where the control flow is handed to the model.

Having built both, I can reason about the trade-off rather than just picking the trendier word:

| | **Pipeline** (Strata) | **Agent** (this project) |
|---|---|---|
| Who controls flow | Developer code | The model |
| Predictability | High — same path every time | Lower — path varies by input |
| Auditability | Strong — fixed stages, easy to trace | Needs more instrumentation |
| Best for | Regulated / high-stakes work where you must guarantee the steps | Open-ended tasks where the right path isn't known in advance |

Neither is "better." A controlled pipeline is a **design choice for predictability and auditability**, not a missing capability. Knowing *when* to reach for each is the actual engineering judgement.

---

## Tech

Python · Anthropic API (`claude-sonnet-4-6`) · hand-written tool-use loop · no agent framework

## Running it

```bash
python3 -m venv venv && source venv/bin/activate
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
python product_agent.py
```

The tool functions return stubbed data so the agent's *behaviour* is the focus. Swapping them for real lookups (a product DB, a specs API) is a drop-in change — the loop and the schemas don't move.

---

## What I'd build next

- Give `check_completeness` real logic so it can return "still missing X" and send the agent back round — exercising the loop across multiple correction cycles.
- Let tools return structured JSON (already half-handled with `json.dumps`) for richer downstream reasoning.
- Add lightweight tracing/observability so each run produces an auditable record of the path taken — the bridge between an agent demo and something production-hardened.
