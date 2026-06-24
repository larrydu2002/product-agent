"""
Product Listing Agent — a hand-written tool-use agent (no framework).

Given a sparse product entry, an LLM autonomously decides which tools to call,
in what order, to research and complete a full product listing — then verifies
its own work.

The control flow is decided by the MODEL, not by this code. The loop only
executes the tool the model names and hands the result back. Which tool, what
order, how many rounds, when to stop — all the model's decisions.
"""

import json
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


# ---------------------------------------------------------------------------
# Tool schemas — what the MODEL reads to decide which tool fits, and when.
# The model only ever sees these descriptions; it never sees the functions below.
# ---------------------------------------------------------------------------

get_product_specs = {
    "name": "get_product_specs",
    "description": "Look up known specifications for a product by name. Use this "
                   "when the product's category, materials, or dimensions are unknown "
                   "and you need factual data before completing the listing.",
    "input_schema": {
        "type": "object",
        "properties": {
            "product_name": {
                "type": "string",
                "description": "The name of the product to look up, e.g. 'Oak dining table'",
            }
        },
        "required": ["product_name"],
    },
}

estimate_missing_fields = {
    "name": "estimate_missing_fields",
    "description": "Compare a product description against the factual specs and report "
                   "which fields are missing from the description.",
    "input_schema": {
        "type": "object",
        "properties": {
            "product_description": {
                "type": "string",
                "description": "The description shown to the customer (category, dimensions, etc.)",
            },
            "product_spec": {
                "type": "string",
                "description": "The factual product specs to compare against",
            },
        },
        "required": ["product_description", "product_spec"],
    },
}

generate_description = {
    "name": "generate_description",
    "description": "Fill in the missing fields and produce a complete product description.",
    "input_schema": {
        "type": "object",
        "properties": {
            "missing_fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The fields missing from the description, e.g. dimension, weight",
            }
        },
        "required": ["missing_fields"],
    },
}

check_completeness = {
    "name": "check_completeness",
    "description": "Compare the product description against the specs and decide "
                   "whether every field is now described.",
    "input_schema": {
        "type": "object",
        "properties": {
            "product_description": {
                "type": "string",
                "description": "The generated product description",
            },
            "product_spec": {
                "type": "string",
                "description": "The factual product specs",
            },
        },
        "required": ["product_description", "product_spec"],
    },
}

tools = [get_product_specs, estimate_missing_fields, generate_description, check_completeness]


# ---------------------------------------------------------------------------
# Tool functions — the HANDS. They take input, return a result. They make no
# decisions and never call each other. (Stubbed data here so the agent's
# behaviour is the focus; swapping in real lookups is a drop-in change.)
# ---------------------------------------------------------------------------

def get_product_specs_fn(product_name):
    return "oak dining table, black, top dimension 1m x 1m, 30kg"

def estimate_missing_fields_fn(product_description, product_spec):
    return "missing: color, material"

def generate_description_fn(missing_fields, product_description, product_spec):
    return "color = black; material = oak"

def check_completeness_fn(product_description, product_spec):
    return "complete"


# ---------------------------------------------------------------------------
# Dispatcher — maps the tool name the model chose to the real function,
# passing the arguments the model supplied (keys match the schemas above).
# ---------------------------------------------------------------------------

def execute_tool(tool_name, tool_input):
    if tool_name == "get_product_specs":
        return get_product_specs_fn(tool_input["product_name"])
    elif tool_name == "estimate_missing_fields":
        return estimate_missing_fields_fn(
            tool_input["product_description"], tool_input["product_spec"])
    elif tool_name == "generate_description":
        return generate_description_fn(
            tool_input["missing_fields"],
            tool_input["product_description"],
            tool_input["product_spec"])
    elif tool_name == "check_completeness":
        return check_completeness_fn(
            tool_input["product_description"], tool_input["product_spec"])


# ---------------------------------------------------------------------------
# The agent loop — the heart of the project.
# The model steers (via stop_reason); this code only serves.
# ---------------------------------------------------------------------------

messages = [
    {"role": "user", "content": "Complete this product listing: {'name': 'Oak dining table'}"}
]

while True:
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )

    # The MODEL decided it's finished — stop.
    if response.stop_reason == "end_turn":
        print("job is done:", response.content)
        break

    # The MODEL wants to use one or more tools.
    if response.stop_reason == "tool_use":
        # Record the model's turn before replying with results (order matters).
        messages.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.type == "tool_use":
                # Make the model's decision visible — this is the agentic path.
                print(f"🔧 Claude chose: {block.name}")
                print(f"   args: {block.input}")

                result = execute_tool(block.name, block.input)
                print(f"   returned: {result}")

                # Hand the result back, tagged to the call it answers.
                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result) if isinstance(result, dict) else str(result),
                    }],
                })
