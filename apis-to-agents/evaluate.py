from classifier import classify

dataset = [
    ("My card was charged twice", "PAYMENT"),
    ("I cannot reset my password", "AUTHENTICATION"),
    ("The website freezes", "TECHNICAL"),
    ("Please add offline support", "FEATURE_REQUEST"),
    ("Thank you for your service", "OTHER")
]

correct = 0

for ticket, expected in dataset:

    predicted = classify(ticket)

    if predicted == expected:
        correct += 1

    print("Ticket:", ticket)
    print("Expected:", expected)
    print("Predicted:", predicted)
    print()

accuracy = correct / len(dataset)

print(f"Accuracy: {accuracy:.2%}")