from classifier import classify
from dataset import DATASET


def evaluate(mode):

    correct = 0
    incorrect = 0
    invalid = 0
    errors = 0

    print(f"\nEvaluating: {mode}\n")

    for ticket, expected in DATASET:

        predicted = classify(ticket, mode=mode)

        if predicted == "ERROR":
            errors += 1

        elif predicted == "INVALID":
            invalid += 1

        elif predicted == expected:
            correct += 1

        else:
            incorrect += 1

        if predicted != expected:
            print("Ticket:", ticket)
            print("Expected:", expected)
            print("Predicted:", predicted)
            print()

    # Exclude API failures from model accuracy
    completed = len(DATASET) - errors

    accuracy = correct / completed if completed else None

    print("Total:", len(DATASET))
    print("Correct:", correct)
    print("Incorrect:", incorrect)
    print("Invalid:", invalid)
    print("API Errors:", errors)

    if accuracy is not None:
        print(f"Accuracy: {accuracy:.2%}")
    else:
        print("Accuracy: unavailable")

    return accuracy


zero_shot = evaluate("zero-shot")
few_shot = evaluate("few-shot")

print("\n--- FINAL COMPARISON ---")

if zero_shot is not None and few_shot is not None:

    print(f"Zero-shot accuracy: {zero_shot:.2%}")
    print(f"Few-shot accuracy: {few_shot:.2%}")

    improvement = (few_shot - zero_shot) * 100

    print(f"Difference: {improvement:+.2f} percentage points")

else:
    print("Insufficient successful API responses.")