#we'll implment a neural network that learns the XOR function
#our objective: Train a neural network to learn this relationship and correctly predict the output for each input combination.

#Why XOR?
#Because XOR is not linearly separable. A single neuron without a hidden layer cannot learn this relationship. We need a hidden layer with non-linear activation.
#This gives us a good reason to build an actual neural network rather than just calculating neuron outputs.

#why XOR specifically:
# | x₁ | x₂ | Output |
# |----|----|--------|
# | 0  | 0  | 0      |
# | 0  | 1  | 1      |
# | 1  | 0  | 1      |
# | 1  | 1  | 0      |
#plot these 4 points on a grid: (0,0), (0,1), (1,0), (1,1) 
#The 1s are on the diagonal, the 0s are on the other diagonal.
# Try drawing a single straight line that puts all 1s on one side and all 0s on the other. You can't. No matter where you put the line, at least one point ends up on the wrong side.
# That's what "not linearly separable" means. And a single neuron can only draw one straight line.  So it's mathematically impossible for one neuron to solve XOR.

#why is this a good traching example?
# It's the smallest problem where a single neuron fails (only 2 inputs, 4 data points)
# Out of all 16 possible 2-input boolean functions, only XOR and XNOR are non-separable

#how do poeple decide how many neurons to use in the hidden layer?
# There is no strict rule. It's often determined by experimentation, cross-validation, and the complexity
#in real world:
# Start small (2–4 hidden neurons)
# Try it — does it learn?
# If not, add more neurons
# If it overfits, add fewer

#approach: We'll use a small feedforward neural network.
#Our architecture:
# Layer	    Neurons	    Activation
# Input	    2	        None
# Hidden	3	        Sigmoid
# Output	1	        Sigmoid

# We'll use:
# - NumPy: Mathematical operations.
# - Sigmoid: Non-linear activation.
# - Binary cross-entropy: Loss function to measure prediction error.
# - Backpropagation: Calculate gradients.
# - Gradient descent: Update weights and biases.
# We'll initially train on all four XOR examples together, using batch gradient descent.

#implmentation plan: define dataset(store i/ps and their expected o/p) -> initialize weights and biases -> forward prop -> calc loss -> back prop -> gradient descent -> repeat for multiple epochs -> evaluate model

import numpy as np

#input dataset for XOR function
X=np.array([[0, 0],
            [0, 1],
            [1, 0],
            [1, 1]])

#ouptut dataset for XOR function
y=np.array([[0],
            [1],
            [1],
            [0]])

# Number of input features
input_neurons = 2

# Number of neurons in the hidden layer
hidden_neurons = 3

# Number of output neurons
output_neurons = 1

# Initialize random weights between input and hidden layers
#This creates a 2×3 grid of random numbers, each multiplied by 0.1 (so they're tiny, around -0.1 to 0.1).
# Why 2×3? Because every input connects to every hidden neuron (input -> hidden). Each row corresponds to an input neuron, and each column corresponds to a hidden neuron.
#         h1    h2    h3
# x1  ───[w]───[w]───[w]    ← row 1
# x2  ───[w]───[w]───[w]    ← row 2   
W1 = np.random.randn(input_neurons, hidden_neurons) * 0.1     

# Initialize biases for the hidden layer, one bias per hidden neuron. This creates a 1×3 grid of zeros, one for each hidden neuron.
b1 = np.zeros((1, hidden_neurons))

# Initialize random weights between hidden and output layers
#hidden -> output
#A 3×1 grid (3 rows, 1 column). Each hidden neuron connects to the single output neuron:
#h1 ───[w]───┐
# h2 ───[w]───┼──→ output
# h3 ───[w]───┘   
W2 = np.random.randn(hidden_neurons, output_neurons) * 0.1

# Initialize bias for the output layer
#one bias for the single output neuron. This creates a 1×1 grid of zeros.
b2 = np.zeros((1, output_neurons))

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

#forward prop
# Calculate weighted sums for the hidden layer
#X is (4,2), W1 is (2,3), b1 is (1,3) so Z1 will be (4,3) after the dot product and broadcasting of b1.
Z1 = np.dot(X, W1) + b1 

# Apply sigmoid activation to the hidden layer
A1 = sigmoid(Z1)

# Calculate weighted sums for the output layer
#A1 is (4,3), W2 is (3,1), b2 is (1,1) so Z2 will be (4,1) after the dot product and broadcasting of b2.
Z2 = np.dot(A1, W2) + b2

# Apply sigmoid activation to get final predictions
A2 = sigmoid(Z2)

print("Predictions:\n", A2)

#loss func calc
# Number of training samples
# here we have 4 training samples (the 4 rows of X)
m = X.shape[0] 

#If your network predicts exactly 0 or exactly 1, you'd be computing log(0) or log(1-1) = log(0). That's undefined.
# Small value to prevent log(0)
# now even if A2 = 0, you compute log(0.00000001) instead of log(0). It's a safety net.
epsilon = 1e-8

# Calculate Binary Cross-Entropy loss
loss = -np.mean(
    y * np.log(A2 + epsilon) +
    (1 - y) * np.log(1 - A2 + epsilon)
)

print("Loss:", loss)

#back propagation
# Calculate output layer error
# prediction - truth
dZ2 = A2 - y

# Calculate how much W2 contributed to the loss
# .T stands for transpose. A1.T is (3,4), dZ2 is (4,1). The dot product results in a (3,1) matrix, which matches the shape of W2.
dW2 = np.dot(A1.T, dZ2) / m

# Calculate how much b2 contributed to the loss
# keedims=True keeps the result as a 2D array (1,1) instead of flattening it to a scalar. This is important for consistent matrix operations later.
db2 = np.sum(dZ2, axis=0, keepdims=True) / m

# Propagate output error backwards into the hidden layer
dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)

# Calculate gradients for hidden layer weights
dW1 = np.dot(X.T, dZ1) / m

# Calculate gradients for hidden layer biases
db1 = np.sum(dZ1, axis=0, keepdims=True) / m

# Learning rate controls the size of each update
learning_rate = 1.0

# Update hidden layer parameters
W1 -= learning_rate * dW1
b1 -= learning_rate * db1

# Update output layer parameters
W2 -= learning_rate * dW2
b2 -= learning_rate * db2

# Train the network for 10,000 iterations
learning_rate = 1.0

for epoch in range(10000):

    # Forward propagation
    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    # Calculate loss
    epsilon = 1e-8
    loss = -np.mean(
        y * np.log(A2 + epsilon) +
        (1 - y) * np.log(1 - A2 + epsilon)
    )

    # Backpropagation
    dZ2 = A2 - y
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    # Gradient descent
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    # Print loss periodically
    #epoch % 1000 == 0 means "only print every 1000th epoch" (0, 1000, 2000, ...)
    #Why? If you printed all 10,000 lines, your terminal would be a wall of text. This gives you a progress report:
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

#final evaluation
# after training, just to see how well the network learned, we can run a final forward pass and check the predictions against the actual outputs.
# Run forward propagation using the trained weights
A1 = sigmoid(np.dot(X, W1) + b1)
A2 = sigmoid(np.dot(A1, W2) + b2)

# Convert probabilities into binary predictions
predictions = (A2 > 0.5).astype(int)

print("\nInputs:\n", X)
print("\nPredictions:\n", predictions)
print("\nActual outputs:\n", y)




