import torch
import torch.nn as nn
import torch.optim as optim    #Optimizers that update model weights during training
import time
from model import Transformer
from data import get_batch, vocab_size, char_to_idx, idx_to_char

# --------------------------------
# 1. Hyperparameters : Hyperparameters are settings that we manually decide before training the model. 
# Unlike weights, they are not directly learned through backpropagation.
# --------------------------------

batch_size = 16   #Instead of processing one sequence at a time, the model processes 16 sequences simultaneously.
context_length = 128   #Each sequence contains 128 tokens. With causal attention, a token can attend to itself and preceding tokens within that sequence.

dim = 128   #Each token is represented by 128 features
n_layers = 4 #Number of Transformer blocks
n_heads = 4     #Number of Query heads
n_kv_heads = 2     #Number of Key and Value heads
hidden_dim = 384    #Expanded dimension inside the FeedForward network

learning_rate = 3e-4    #Controls the scale of weight updates during training, A very large learning rate can cause unstable training, while a very small learning rate can make learning extremely slow.
max_iters = 5000     #The intended training loop will perform 5,000 training iterations. Each iteration generally consists of getting a batch, making predictions, calculating loss, backpropagating and updating weights.
eval_interval = 250   #Every 250 training iterations, we'll evaluate how well the model is learning.
eval_iters = 20   #During each evaluation, we'll calculate loss across 20 batches and average it to obtain a more reliable estimate of performance.

# --------------------------------
# 2. Device selection
# --------------------------------

device = (
    "cuda" if torch.cuda.is_available()      #CUDA (Compute Unified Device Architecture) is a parallel computing platform developed by NVIDIA that allows developers to use NVIDIA GPUs for general-purpose computations, not just graphics.
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Using device:", device)


# --------------------------------
# 3. Initialize model
# --------------------------------

model = Transformer(
    vocab_size=vocab_size,
    dim=dim,
    n_layers=n_layers,
    n_heads=n_heads,
    n_kv_heads=n_kv_heads,
    hidden_dim=hidden_dim,
    max_seq_len=context_length
).to(device)     #.to(device) moves the model's parameters to the selected device (GPU, MPS, or CPU) for computation.

total_params = sum(p.numel() for p in model.parameters())

print("Total parameters:", total_params)


# --------------------------------
# 4. Initialize optimizer
# Initially, our model contains randomly initialized weights. Because of this, its predictions will generally be poor.
# An optimizer updates these weights to reduce prediction errors.
# --------------------------------

optimizer = optim.AdamW( #AdamW stands for Adam with decoupled Weight Decay, most commonly used optimizer for training deep learning models. It combines the benefits of the Adam optimizer with weight decay regularization.
    model.parameters(),
    lr=learning_rate
)


# --------------------------------
# 5. Loss evaluation
# --------------------------------

@torch.no_grad() #This decorator disables gradient calculations, which reduces memory consumption and speeds up computations during evaluation. We don't need gradients when we're just evaluating the model's performance.
def estimate_loss():

    out = {}  #an empty dict that will eventually store the av training and validation losses.

    model.eval() #pytorch models have 2 modes: model.train() is the training mode while model.eval() is the evaluation mode

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            # Retrieve a batch
            x, y = get_batch(
                split, batch_size, context_length
            )

            # Move tensors to the selected device
            x = x.to(device)
            y = y.to(device)

            # Forward pass
            logits = model(x)

            # Calculate prediction error
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            # Store batch loss
            losses[k] = loss.item()

        # Calculate average loss
        out[split] = losses.mean().item()

    # Restore training mode
    model.train()

    return out


# --------------------------------
# 6. Training loop
#this is the actual training loop, until now we were preparing the dataset, construcitng the model, initializing the optimizer, and defining the loss evaluation function. Now we will train the model using the training data.
# --------------------------------
start_time = time.time()
print("Starting training...")

model.train()

for step in range(max_iters):

    # Get training batch
    x, y = get_batch("train", batch_size, context_length)

    # Move data to selected device
    x = x.to(device)
    y = y.to(device)

    # Forward pass
    logits = model(x)

    # Calculate loss
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update model weights
    optimizer.step()

    # Print training progress
    if step % 50 == 0:
        print(
            f"Step {step}/{max_iters} | "
            f"Loss: {loss.item():.4f}"
        )

    # Evaluate model
    if step % eval_interval == 0 or step == max_iters - 1:

        losses = estimate_loss()

        print(
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f}"
        )

print("Training completed!")
total_time = time.time() - start_time

print(f"Training time: {total_time / 60:.2f} minutes")
# --------------------------------
# 7. Save trained model
# --------------------------------

config = {
    "vocab_size": vocab_size,
    "dim": dim,
    "n_layers": n_layers,
    "n_heads": n_heads,
    "n_kv_heads": n_kv_heads,
    "hidden_dim": hidden_dim,
    "max_seq_len": context_length
}

#A checkpoint is needed to preserve what your model has learned during training, so you don't have to train it from scratch every time you want to use it.
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "config": config,
    "char_to_idx": char_to_idx,
    "idx_to_char": idx_to_char,
    "step": step
}

torch.save(checkpoint, "checkpoint.pt")

print("Model saved successfully!")