from extractor import extract_ticket

ticket = """
My payment of Rs. 2500 was deducted twice.
Please refund it urgently.
My order ID is ORD123.
"""

result = extract_ticket(ticket)

print(result.model_dump_json(indent=2))

print("Category:", result.category)
print("Priority:", result.priority)
print("Amount:", result.amount)