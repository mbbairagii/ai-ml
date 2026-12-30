from llm import ask
from prompts import ZERO_SHOT_PROMPT, FEW_SHOT_PROMPT

CATEGORIES = {
    "PAYMENT",
    "AUTHENTICATION",
    "TECHNICAL",
    "FEATURE_REQUEST",
    "OTHER"
}


def classify(ticket, mode="zero-shot"):

    # Select the prompting strategy
    if mode == "zero-shot":
        template = ZERO_SHOT_PROMPT

    elif mode == "few-shot":
        template = FEW_SHOT_PROMPT

    else:
        raise ValueError("Invalid classification mode")

    # Insert the ticket into the prompt
    prompt = template.format(ticket=ticket)

    response = ask(prompt, temperature=0.1)

    # Handle API failures
    if "error" in response:
        print(response["error"])
        return "ERROR"

    # Extract and normalise the response
    result = (response.get("text") or "").strip().upper()

    # Validate the category
    if result not in CATEGORIES:
        return "INVALID"

    return result