import torch 
import torch.nn as nn    #Imports PyTorch's neural-network module and gives it the shorter name nn.

# --------------------------------
# 1. RMSNorm
# --------------------------------
#Input vectors → Normalization → Output
class RMSNorm(nn.Module):     #nn.module is the base class for pytorch nn components

#self: The particular RMSNorm object we're creating.
# dim: The number of features in each vector.
# eps: A tiny number used for numerical stability.
    def __init__(self, dim, eps=1e-6):      #__init__ is a special Python method that runs whenever we create an object of this class.
        super().__init__()         #This calls the constructor of the parent class, nn.Module. It ensures PyTorch initializes its internal module machinery correctly.

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        #torch.ones() create a vector of ones, nn.Parameter() tells pytorch that this vector is a learnable parameter
        #self.weight stores this learnable vector inside out rmsnorm object
        #why do we need it? RMSNorm first normalizes the input, then multiplies it by this learnable weight. This gives the model flexibility to adjust the scale of its representations.

    def forward(self, x):  #x is our input tensor

        rms = torch.sqrt(
            x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )

        return (x / rms) * self.weight


# --------------------------------
# MiniLLM
# --------------------------------
#Token IDs → Embeddings → Output
class MiniLLM(nn.Module):

    def __init__(self, vocab_size, d_model):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, d_model)     #this creates our embedding layer

    def forward(self, idx):

        x = self.token_emb(idx)

        return x


# --------------------------------
# 2. RoPE frequency precomputation
# --------------------------------
#precompute_rope_freqs(): Assigns different rotation frequencies to dimension pairs, calculates rotation angles (position × frequency), 
# and precomputes their sine and cosine values for reuse.
def precompute_rope_freqs(head_dim, max_seq_len, base=10000.0):

    # head_dim: number of dimensions in one attention head
    # max_seq_len: maximum number of tokens in the context
    # base: controls the distribution of rotation frequencies

    # We divide the head dimensions into pairs because
    # each rotation happens in a 2D plane.

    # Example: head_dim = 8
    # Dimension pairs: (0,1), (2,3), (4,5), (6,7)

    inv_freq = 1.0 / (
        base ** (
            torch.arange(0, head_dim, 2).float() / head_dim
        )
    )

    # Each pair gets a different rotation speed.
    # For head_dim = 8:
    # inv_freq = [1.0, 0.1, 0.01, 0.001]
    # Fast frequencies capture fine positional differences.
    # Slow frequencies provide longer-range positional signals.

    positions = torch.arange(max_seq_len).float()

    # Example: max_seq_len = 4
    # positions = [0., 1., 2., 3.]

    # Rotation angle = position * frequency
    # Outer product calculates an angle for every
    # token position and every dimension pair.

    angles = torch.outer(positions, inv_freq)

    # Shape: [max_seq_len, head_dim // 2]

    # Precompute sine and cosine because these values
    # are fixed and will be reused during forward passes.

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


# --------------------------------
# 3. Apply RoPE
# --------------------------------
#apply_rope(): Splits Q/K vectors into dimension pairs, rotates each pair using the precomputed sine and cosine values, 
# and reconstructs the vectors so attention naturally captures relative positions.
def apply_rope(x, cos, sin):

    # x is either the Query or Key tensor.
    # Shape: [batch, n_heads, seq_len, head_dim]

    seq_len = x.shape[2]

    # Select only the positions present in the input.
    # Add dimensions for broadcasting across batches
    # and attention heads.

    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    # Extract even and odd indexed dimensions.
    # These represent the two coordinates of each 2D pair.

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    # Apply the 2D rotation equations.

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    # Combine the rotated coordinates back into pairs
    # and restore the original tensor shape.

    return torch.stack([out1, out2], dim=-1).flatten(-2)


# --------------------------------
# 4. Repeat KV heads for GQA
# --------------------------------
# In GQA, multiple Query heads share the same Key and Value head.
# repeat_kv() repeats each KV head n_rep times to match the number of Query heads.
# Example: 8 Query heads, 2 KV heads -> n_rep = 8/2 = 4

def repeat_kv(x, n_rep):
    # x: Key or Value tensor
    # n_rep: Number of times each KV head needs to be repeated

    if n_rep == 1:
        return x  # No repetition needed, return original tensor

    b, n_kv, seq, hd = x.shape
    # b: Batch size
    # n_kv: Number of KV heads
    # seq: Sequence length (number of tokens)
    # hd: Head dimension (number of features per head)
    # Example shape: (1, 2, 5, 64)

    return (
        x[:, :, None, :, :]
        # ':' selects all elements along a dimension.
        # None inserts a new dimension of size 1.
        # Equivalent to x.unsqueeze(2)
        # Shape: (1, 2, 5, 64) -> (1, 2, 1, 5, 64)

        .expand(b, n_kv, n_rep, seq, hd)
        # Expands the new dimension from 1 to n_rep.
        # Repeats each KV head without actually copying data.
        # Shape: (1, 2, 1, 5, 64) -> (1, 2, 4, 5, 64)
        # [[K1, K1, K1, K1], [K2, K2, K2, K2]]

        .reshape(b, n_kv * n_rep, seq, hd)
        # Merges the KV head and repetition dimensions.
        # Shape: (1, 2, 4, 5, 64) -> (1, 8, 5, 64)
        # [K1, K1, K1, K1, K2, K2, K2, K2]
        # reshape() may allocate new memory.
        # Now the number of KV heads matches the Query heads.
    )

#We create a class because GQA contains weights that need to be stored and learned during training.
class GroupedQueryAttention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()

        self.n_heads = n_heads        #Why self? Because we want the GQA object to remember these values so that we can use them later inside forward()
        self.n_kv_heads = n_kv_heads

        assert dim % n_heads == 0
        assert n_heads % n_kv_heads == 0

        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        #learnable leayers for projecting the input into Query, Key, and Value spaces.
        #wq: Projects the input into Query space for all Query heads.
        #wk: Projects the input into Key space for all KV heads.
        #wv: Projects the input into Value space for all KV heads.
        #wo: Projects the output from the attention mechanism back into the original dimension.
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x, cos, sin):

        # The forward function defines how input embeddings
        # are processed through the attention mechanism.
        # It determines how tokens interact with each other
        # and collect relevant contextual information.

        # x: input token representations
        # cos, sin: precomputed values used by RoPE

        # B = batch size (number of sequences)
        # T = sequence length (number of tokens)
        # C = embedding dimension (features per token)

        B, T, C = x.shape


        # --------------------------------
        # STEP 1: Linear Projection
        # --------------------------------

        # Initially, x contains general token representations.
        # We use three different learnable linear layers to
        # generate Query, Key and Value representations.

        # Query: What information am I looking for?
        # Key: What information can I be matched against?
        # Value: What information do I actually provide?

        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        # Why projection first?
        # Because we need to generate the actual Q and K vectors
        # before applying positional rotations to them using RoPE.

        # Shape of q: (B, T, n_heads * head_dim)
        # Shape of k: (B, T, n_kv_heads * head_dim)
        # Shape of v: (B, T, n_kv_heads * head_dim)


        # --------------------------------
        # STEP 2: Separate Attention Heads
        # --------------------------------

        # Currently, the features of all attention heads
        # are combined into a single dimension.

        # view() reshapes the tensors to separate individual heads
        # without changing their actual values.

        # Different attention heads can learn different
        # relationships between tokens.

        # In GQA, the number of Key and Value heads is
        # smaller than the number of Query heads.

        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_kv_heads, self.head_dim)
        v = v.view(B, T, self.n_kv_heads, self.head_dim)

        # Why reshape before RoPE?
        # Because RoPE rotates pairs of features within
        # each individual attention head.


        # --------------------------------
        # STEP 3: Transpose
        # --------------------------------

        # transpose(1, 2) swaps dimensions 1 and 2.

        # Before transpose:
        # (B, T, number_of_heads, head_dim)

        # After transpose:
        # (B, number_of_heads, T, head_dim)

        # Why do we need this?
        # torch.matmul() performs matrix multiplication
        # on the last two dimensions.

        # We want each attention head to independently
        # calculate relationships between all tokens.

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)


        # --------------------------------
        # STEP 4: Apply RoPE
        # --------------------------------

        # RoPE stands for Rotary Positional Embedding.

        # It rotates Query and Key vectors according to
        # their token positions so that attention can
        # capture relative positional relationships.

        # We apply RoPE only to Q and K because they are
        # responsible for calculating attention scores.

        # V is not rotated because it carries the information
        # that will be collected using those attention scores.

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)


        # --------------------------------
        # STEP 5: Repeat Key and Value Heads
        # --------------------------------

        # In GQA, multiple Query heads share the same
        # Key and Value heads.

        # Example:
        # Number of Query heads = 8
        # Number of KV heads = 2
        # n_rep = 8 // 2 = 4

        # Before repetition:
        # K = [K1, K2]

        # After repetition:
        # K = [K1, K1, K1, K1, K2, K2, K2, K2]

        # This allows every Query head to have a corresponding
        # Key and Value head during attention computation.

        # Why repeat AFTER RoPE?
        # Because rotating 2 original Key heads and then
        # repeating them is more efficient than repeating
        # them into 8 heads and rotating all 8.

        # Both approaches produce the same mathematical result,
        # but this order avoids redundant rotation computations.

        # Repetition does not introduce new learnable parameters.

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        # All three tensors now have the same shape:
        # (B, n_heads, T, head_dim)


        # --------------------------------
        # STEP 6: Scaled Dot-Product Scores
        # --------------------------------

        # Attention scores measure how relevant each token
        # is to every other token for a particular head.

        # Formula: QK^T / sqrt(head_dim)

        # k.transpose(-2, -1) swaps the last two dimensions.
        # -1 represents the last dimension.
        # -2 represents the second-last dimension.

        # Q shape:   (B, n_heads, T, head_dim)
        # K^T shape: (B, n_heads, head_dim, T)

        # Matrix multiplication:
        # (T, head_dim) * (head_dim, T) = (T, T)

        # Why divide by sqrt(head_dim)?
        # As the number of features increases, dot products
        # can become very large.

        # Large scores can cause softmax to become excessively
        # confident, resulting in very small gradients.

        # Scaling helps maintain numerical and training stability.

        scores = torch.matmul(q, k.transpose(-2, -1)) / (
            self.head_dim ** 0.5
        )

        # Shape of scores: (B, n_heads, T, T)

        # Each row represents a Query token.
        # Each column represents a Key token.

        # These are raw attention scores, not probabilities.


        # --------------------------------
        # STEP 7: Create a Causal Mask
        # --------------------------------

        # What is a mask?
        # A mask is a matrix that acts like a filter.
        # It determines which positions are allowed and
        # which positions must be blocked.

        # What is a causal mask?
        # A causal mask is a specific type of mask that
        # prevents tokens from attending to future tokens.

        # Why do we need it?
        # Our LLM is trained to predict the next token.
        # If it can see future tokens during training,
        # it would already know the answer it must predict.

        # Example: "I love eating mangoes"
        # I       -> can see I
        # love    -> can see I, love
        # eating  -> can see I, love, eating
        # mangoes -> can see I, love, eating, mangoes

        # torch.ones(T, T):
        # Creates a square matrix of size T x T filled with ones.

        # dtype=torch.bool:
        # Creates a Boolean matrix containing True and False.
        # In our mask:
        # True  = block attention
        # False = allow attention

        # device=x.device:
        # Creates the mask on the same CPU or GPU as x
        # to avoid device mismatch errors.

        # torch.triu():
        # Retains the upper triangular portion of the matrix
        # and sets the remaining elements to False.

        # diagonal=1:
        # Starts from one position above the main diagonal.
        # This allows each token to attend to itself and
        # previous tokens, but not future tokens.

        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )

        # For T = 4, the resulting mask is:
        #
        # [[False, True,  True,  True ],
        #  [False, False, True,  True ],
        #  [False, False, False, True ],
        #  [False, False, False, False]]

        # Shape of mask: (T, T)

        # Creating the mask alone does not modify
        # our attention scores.


        # --------------------------------
        # STEP 8: Apply the Causal Mask
        # --------------------------------

        # masked_fill() replaces values in a tensor wherever
        # the corresponding mask position is True.

        # Wherever the mask is True:
        # Replace the attention score with negative infinity.

        # Wherever the mask is False:
        # Keep the original attention score unchanged.

        # Why negative infinity instead of zero?
        # In the next step, softmax converts attention scores
        # into probabilities using exponentiation.

        # e^0 = 1
        # e^(-infinity) = 0

        # If we use zero, future tokens would still receive
        # some attention probability after softmax.

        # Using negative infinity ensures that future tokens
        # receive exactly zero attention probability.

        # PyTorch automatically broadcasts the (T, T) mask
        # across all batches and attention heads.

        scores = scores.masked_fill(mask, float("-inf"))

        # Shape of masked scores: (B, n_heads, T, T)

        # --------------------------------
        # STEP 9: Apply Softmax
        # --------------------------------

        # Convert raw attention scores into probabilities.
        # dim=-1 applies softmax across all Key tokens
        # for each Query token.

        # Each row now sums to 1.
        # Future tokens with -infinity scores receive
        # zero probability.

        attn = torch.softmax(scores, dim=-1)

        # Shape: (B, n_heads, T, T)


        # --------------------------------
        # STEP 10: Collect Information
        # --------------------------------

        # Q and K determine how much attention each token receives.
        # V contains the actual information of each token.

        # Multiply attention probabilities with V to collect
        # a weighted combination of relevant token information.

        out = torch.matmul(attn, v)

        # Shape: (B, n_heads, T, head_dim)


        # --------------------------------
        # STEP 11: Combine Attention Heads
        # --------------------------------

        # Swap the heads and tokens dimensions back.
        # contiguous() ensures the tensor is stored in a
        # suitable memory layout for view().

        out = out.transpose(1, 2).contiguous()

        # Shape: (B, T, n_heads, head_dim)

        # Combine all attention heads into a single vector
        # for each token.
        # C = n_heads * head_dim

        out = out.view(B, T, C)

        # Shape: (B, T, C)


        # --------------------------------
        # STEP 12: Output Projection
        # --------------------------------

        # Pass the combined heads through a learnable linear
        # layer to mix information from different heads.

        # Return the updated contextual token representations.

        return self.wo(out)




# --------------------------------
# FFN (using swiglu activation)
# --------------------------------
class FeedForward(nn.Module):

    def __init__(self, dim, hidden_dim):
        super().__init__()

        # dim: original embedding dimension
        # hidden_dim: expanded intermediate dimension

        # Gate projection:
        # Learns how to control the flow of information.
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)

        # Down projection:
        # Reduces the expanded dimension back to dim.
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

        # Up projection:
        # Generates the information that will be gated.
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):

        # STEP 1: Gate pathway
        # Perform linear transformation followed by SiLU.
        # Determines how to modulate each information feature.
        gate = torch.nn.functional.silu(self.w1(x))

        # STEP 2: Information pathway
        # Perform linear transformation without activation.
        # Generates the information to be controlled.
        up = self.w3(x)

        # STEP 3: Element-wise multiplication
        # Multiply corresponding features of both pathways.
        # The gate can suppress, amplify or modify information.
        hidden = gate * up

        # STEP 4: Down projection
        # Reduce hidden_dim back to the original dimension
        # and return the transformed token representations.
        return self.w2(hidden)


# --------------------------------
# Transformer block (Attention + FeedForward)
# --------------------------------
class TransformerBlock(nn.Module):

    def __init__(self, dim, n_heads, n_kv_heads, hidden_dim):
        super().__init__()

        # dim: original embedding dimension
        # n_heads: number of Query heads
        # n_kv_heads: number of Key and Value heads
        # hidden_dim: expanded dimension inside FeedForward

        # Attention mechanism:
        # Allows tokens to communicate with other tokens
        # and collect relevant contextual information.
        self.attention = GroupedQueryAttention(
            dim, n_heads, n_kv_heads
        )

        # FeedForward network:
        # Processes and refines the information collected
        # by attention using the SwiGLU mechanism.
        self.feed_forward = FeedForward(dim, hidden_dim)

        # Normalization before attention:
        # Controls the magnitude of input features
        # for stable computation and training.
        self.attention_norm = RMSNorm(dim)

        # Normalization before FeedForward:
        # Normalizes the updated token representations
        # before further processing.
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x, cos, sin):

        # x: input token representations
        # cos, sin: precomputed positional values for RoPE

        # STEP 1: Attention with residual connection

        # First, normalize x using RMSNorm.
        # Then, pass normalized x through GQA.
        # Finally, add the attention output to the original x.

        # This addition is called a residual connection.
        # It preserves a direct path for the original information
        # and helps gradients flow through deep networks.

        x = x + self.attention(
            self.attention_norm(x), cos, sin
        )

        # STEP 2: FeedForward with residual connection

        # Normalize the updated x again.
        # Pass it through the FeedForward network.
        # Add the FeedForward output to the updated x.

        x = x + self.feed_forward(self.ffn_norm(x))

        # STEP 3: Return the updated token representations.
        # Input and output shapes remain (B, T, dim).

        return x


# Complete Transformer model that combines embeddings,
# multiple transformer blocks, RoPE and the output layer
# to predict the next token.

class Transformer(nn.Module):
    def __init__(self, vocab_size, dim, n_layers,
                 n_heads, n_kv_heads, hidden_dim, max_seq_len):
        super().__init__()

        # Convert token IDs into learnable numerical vectors.
        self.tok_embeddings = nn.Embedding(vocab_size, dim)

        # Create multiple transformer blocks to repeatedly
        # process and refine token representations.
        self.layers = nn.ModuleList([
            TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim)
            for _ in range(n_layers)
        ])

        # Normalize final representations and convert them
        # into scores for every token in the vocabulary.
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)

        # Precompute positional information using RoPE
        # to avoid recalculating it during every forward pass.
        self.max_seq_len = max_seq_len
        head_dim = dim // n_heads

        cos, sin = precompute_rope_freqs(head_dim, max_seq_len)

        # Store RoPE values as part of the model without
        # making them learnable parameters.
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, tokens):
        B, T = tokens.shape

        # Ensure the input does not exceed the supported sequence length.
        assert T <= self.max_seq_len

        # Convert input tokens into vectors and select
        # positional information for the current sequence.
        x = self.tok_embeddings(tokens)
        cos = self.cos[:T]
        sin = self.sin[:T]

        # Pass token representations through each transformer block
        # to learn and refine contextual information.
        for layer in self.layers:
            x = layer(x, cos, sin)

        # Normalize the final representations and generate
        # vocabulary scores for next-token prediction.
        x = self.norm(x)
        logits = self.output(x)

        return logits
    
# --------------------------------
# Test
# --------------------------------
# --------------------------------
# 8. Test the model
# --------------------------------

if __name__ == "__main__":

    # Initialize a small transformer model
    model = Transformer(
        vocab_size=1000,
        dim=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=256,
        max_seq_len=128
    )

    # Generate random token IDs for testing
    tokens = torch.randint(0, 1000, (2, 16))

    # Perform forward pass
    logits = model(tokens)

    # Verify input and output dimensions
    print("Input shape:", tokens.shape)
    print("Output shape:", logits.shape)

    # Count total trainable parameters
    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)

    # Generate dummy target tokens
    targets = torch.randint(0, 1000, (2, 16))

    # Calculate loss
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, 1000),
        targets.reshape(-1)
    )

    print("Loss:", loss.item())

    # Test backpropagation
    loss.backward()

    print("Backward pass successful!")
    print("Model test completed successfully!")

    