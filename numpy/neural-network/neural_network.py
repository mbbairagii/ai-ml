#simple neural netwrok with 2 inputs and 1 output(single neuron)

import numpy as np

inputs=np.array([4.0, 2.0])
weights=np.array([0.3, 0.9]) #Weights determine the importance of each input.
bias=0.5 #Bias gives the neuron flexibility to shift its output independently of the input values.
z=np.dot(inputs, weights)+bias 
output=1/(1+np.exp(-z)) #sigmoid activation function, Without activation functions, stacking multiple neural network layers would still result in a linear transformation.

print("weighted sum (z):", z)
print("Output of the neural network:", output)