CLASSIFIER_PROMPT = """
Classify the support ticket into exactly one category.

Categories:
- PAYMENT: Billing, transactions, refunds and charges.
- AUTHENTICATION: Login, passwords and identity verification.
- TECHNICAL: Bugs, crashes and malfunctioning features.
- FEATURE_REQUEST: Requests for new features or improvements.
- OTHER: Anything that does not fit the above categories.

Return only the category name.
Do not include explanations.
"""

ZERO_SHOT_PROMPT = CLASSIFIER_PROMPT + """

Ticket: {ticket}
Category:
"""

FEW_SHOT_PROMPT = CLASSIFIER_PROMPT + """

Examples:

Ticket: My card was charged twice.
Category: PAYMENT

Ticket: I cannot reset my password.
Category: AUTHENTICATION

Ticket: The website freezes.
Category: TECHNICAL

Ticket: Please add offline support.
Category: FEATURE_REQUEST

Ticket: Thank you for your service.
Category: OTHER

Now classify the following ticket.

Ticket: {ticket}
Category:
"""