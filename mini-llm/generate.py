import torch
import torch.nn.functional as F
from model import Transformer

# --------------------------------
# 1. Device selection
# --------------------------------

# Use NVIDIA GPU, Apple GPU or CPU depending on availability
device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# --------------------------------
# 2. Load checkpoint
# --------------------------------

# Load the file containing our trained model
checkpoint = torch.load(
    "checkpoint.pt",
    map_location=device
)

# Retrieve the original model settings
config = checkpoint["config"]

# Rebuild the same Transformer architecture
# ** unpacks the dictionary into function arguments
model = Transformer(**config).to(device)

# Replace random weights with our trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Switch to evaluation mode instead of training mode
model.eval()

# --------------------------------
# 3. Tokenizer
# --------------------------------

# Retrieve the vocabulary mappings used during training
char_to_idx = checkpoint["char_to_idx"]
idx_to_char = checkpoint["idx_to_char"]

# Convert characters into numbers
def encode(text):
    return [char_to_idx[c] for c in text]

# Convert numbers back into characters
def decode(ids):
    return "".join(idx_to_char[i] for i in ids)

print("Model loaded successfully!")


# --------------------------------
# 4. Autoregressive generation
# --------------------------------

# Autoregressive = predict one token, append it and repeat
# No gradients needed because we are not training

@torch.no_grad()
def generate(prompt, max_new_tokens=500, temperature=0.8):

    # Model needs at least one character to start
    if not prompt:
        raise ValueError("Prompt cannot be empty")

    # Temperature must be positive to avoid invalid division
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    # Convert prompt into token IDs and then into a tensor
    # unsqueeze(0) adds the batch dimension: (T) -> (1, T)
    tokens = torch.tensor(
        encode(prompt),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    # Generate one new character in every iteration
    for _ in range(max_new_tokens):

        # Model can only process 128 characters at once
        # Take the latest 128 characters as input
        tokens_cond = tokens[:, -config["max_seq_len"]:]

        # Pass tokens through the model to get prediction scores
        # logits = raw scores for every possible character
        logits = model(tokens_cond)

        # Keep only the last position's predictions
        # Because we only want to predict the next character
        logits = logits[:, -1, :]

        # Temperature controls randomness
        # Low = more predictable, high = more random
        logits = logits / temperature

        # Softmax converts raw scores into probabilities
        # All probabilities together sum to 1
        probs = F.softmax(logits, dim=-1)

        # Randomly select a character based on its probability
        # Higher probability = higher chance of being selected
        next_token = torch.multinomial(
            probs, num_samples=1
        )

        # Append the new token to the existing sequence
        # It becomes part of the input for the next prediction
        tokens = torch.cat((tokens, next_token), dim=1)

    # Remove batch dimension, convert to list and decode into text
    return decode(tokens[0].tolist())


# --------------------------------
# 5. Test generation
# --------------------------------

# Only execute when generate.py is run directly
if __name__ == "__main__":

    # Generate 500 new characters starting with "ROMEO:"
    print(generate(
        prompt="ROMEO:\n",
        max_new_tokens=500,
        temperature=0.8
    ))