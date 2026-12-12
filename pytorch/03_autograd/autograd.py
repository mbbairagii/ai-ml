#pytprch can help calc gradiesnts automatically 
#3. Why does this matter in AI/ML?
# During neural network training:
# 1. The model makes a prediction.
# 2. We calculate how wrong that prediction is using a loss function.
# 3. Autograd calculates gradients of the loss with respect to the model's parameters.
# 4. The optimizer uses those gradients to update the parameters.

import torch

x = torch.tensor(3.0, requires_grad=True)

y = x ** 2

y.backward() #	Calculate gradients using backpropagation.

print(x.grad) #Access the calculated gradient.