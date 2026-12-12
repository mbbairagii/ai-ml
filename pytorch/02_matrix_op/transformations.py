import torch
import math

v=torch.tensor([1.0 ,0.0])
print("orig vector:",v)


# Rotation matrix (90 degrees counterclockwise)
rotate_90 = torch.tensor([
    [0., -1.],
    [1.,  0.]
])

print(rotate_90)


rotated = rotate_90 @ v     #The @ operator performs matrix multiplication.

print("After rotation:", rotated)

# Rotation matrix (45 degrees)
angle = math.radians(45)
rotate_45 = torch.tensor([[math.cos(angle), -math.sin(angle)],
                           [math.sin(angle),  math.cos(angle)]])

rotated_45 = rotate_45 @ v
print(f"After 45° rotation: [{rotated_45[0]:.3f}, {rotated_45[1]:.3f}]")


print("------------------------------------------------------------------------------------------------")

#pytorch internals
#1) data_ptr
#It returns the memory address where the tensor's data begins.
x = torch.tensor([10, 20, 30, 40])

print(x)
print(x.data_ptr())


#2)stride() tells PyTorch how many memory positions it needs to jump to move along each dimension of a tensor.
y = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
print(y.shape)
print(y.stride())



#When PyTorch creates a normal 2D tensor, its elements are stored sequentially in memory. This is called a contiguous tensor.
#when we transpose:Logically, the rows and columns have been swapped. PyTorch doesn't necessarily move the actual data around in memory.
#Instead, it changes the way it reads that memory. That's why the transposed tensor is often non-contiguous.
#why should we care? bcz certain op like view() require a compatible memory layout and z1=y1.view() can fail bcz y1 is non-contiguous.
#but we can make it work using: z1 = y1.contiguous().view(6)
x1 = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

y1 = x1.T

print(x1.is_contiguous())  # True
print(y1.is_contiguous())  # False