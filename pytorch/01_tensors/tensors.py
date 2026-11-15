#scalar tensor i.e. a tensor with 0 dimensions
import torch
scalar_tensor = torch.tensor(5)
print(scalar_tensor)
print(scalar_tensor.ndim)  # Output: 0
print(scalar_tensor.shape)  # Output: torch.Size([])

print("-----------------------------------------------------------------------------")

#vector tensor i.e. a tensor with 1 dimension
vector_tensor = torch.tensor([1, 2, 3, 4, 5])
print(vector_tensor)
print(vector_tensor.ndim)  # Output: 1
print(vector_tensor.shape)  # Output: torch.Size([5])
print(vector_tensor.size())
print(vector_tensor.numel())  #total number of elements

print("-----------------------------------------------------------------------------")

#matrix tensor i.e. a tensor with 2 dimensions
matrix_tensor = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
print(matrix_tensor)
print(matrix_tensor.ndim)
print(matrix_tensor.shape)
print(matrix_tensor.size())
print(matrix_tensor.numel())

print("-----------------------------------------------------------------------------")

#3D tensor i.e. a tensor with 3 dimensions
tensor_3d = torch.tensor([
    [
        [1, 2, 3],
        [4, 5, 6]
    ],
    [
        [7, 8, 9],
        [10, 11, 12]
    ]
])

print(tensor_3d)
print("Shape:", tensor_3d.shape)
print("Dimensions:", tensor_3d.dim())
print("Number of elements:", tensor_3d.numel())

print("-----------------------------------------------------------------------------")

#4D tensor i.e. a tesnor with 4 dimensions = multiple 3D tensors grouped together.
# Suppose we have:
# - 8 images.
# - Each image has 3 color channels.
# - Each image is 64 × 64 pixels.
# The shape would be: [8,3,64,64]
# Here:
# - 8 = number of images (batch size).
# - 3 = color channels (RGB).
# - 64 = height.
# - 64 = width.

tensor_4d = torch.zeros(8, 3, 64, 64)             #representation used in multi-head attention.

print("Shape:", tensor_4d.shape)
print("Dimensions:", tensor_4d.dim())
print("total number of elements:", tensor_4d.numel())

print("-----------------------------------------------------------------------------")

#5D tensor i.e. a tensor with 5 dimensions
#example: a video
# Imagine:
# - 2 videos.
# - 10 frames per video.
# - 3 colour channels per frame.
# - 64 pixels in height.
# - 64 pixels in width.
# Its shape would be: [2,10,3,64,64]
# Understand the shape:
# Dimension	        Meaning
# 2	             Number of videos
# 10	         Frames per video
# 3	               RGB channels
# 64	             Height
# 64	              Width

# This is commonly represented as: [Batch, Frames, Channels, Height, Width]

tensor_5d = torch.zeros(2, 10, 3, 64, 64)        #It creates a tensor filled entirely with zeros.

print("Shape:", tensor_5d.shape)
print("Dimensions:", tensor_5d.dim())
print("Total elements:", tensor_5d.numel())

print("-----------------------------------------------------------------------------")

#view() in tensors: Used to reshape a tensor without changing its underlying data.
#a bit different from view() in tensors

# Original tensor
x = torch.arange(12)

print("Original tensor:", x)
print("Original shape:", x.shape)

# Reshape into 3 rows and 4 columns
y = x.view(3, 4)

print("\nReshaped tensor:")
print(y)
print("New shape:", y.shape)

#PyTorch can automatically calculate one dimension for you, use -1 for only one dimension in a reshape.

print("-----------------------------------------------------------------------------")

#permute() in tensors: it reorders the dimensions (axes) of a tensor.
#suppose we have a 3d tensor:
x = torch.zeros(2, 3, 4)
#its shape is (2,3,4) , now lets label its dimensions i.e. dim 0=2, dim 1=3, dim 2=4
y = x.permute(2, 0, 1)
print("New shape:", y.shape)     #ouput: (4,2,3)