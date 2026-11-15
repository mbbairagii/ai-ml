import numpy as np

# Create a 1D array
a = np.array([10, 20, 30, 40])
print(a)

print("----------------------------------------------------------------------------------------")

# create a 1d array of zeros
b = np.zeros(5) #by deafult elements in float64 Because NumPy assumes these arrays may be used in mathematical computations involving decimals. Floating-point arrays are a convenient default for numerical work. same for np.ones.If you want integers, explicitly specify the type
print(b)

print("----------------------------------------------------------------------------------------")

#create a 1d array of ones
c = np.ones(5)
print(c)

print("----------------------------------------------------------------------------------------")

#create a sequence of numbers
d = np.arange(0, 10, 2)  # start, stop, step
print(d)

print("----------------------------------------------------------------------------------------")

#Creates a specified number of equally spaced values.
e= np.linspace(0, 1, 5)  # start, stop, num
print(e)

print("----------------------------------------------------------------------------------------")

#create a 2D array
f = np.array([[1, 2, 3], [4, 5, 6]])
print(f)

print("----------------------------------------------------------------------------------------")

#shape dimension and size of the array (can be used for obv 1d as well)
print("Shape of f:", f.shape) #gives (rows, columns)
print("Dimension of f:", f.ndim) #gives the number of dimensions
print("Size of f:", f.size) #gives the total number of elements

print("----------------------------------------------------------------------------------------")

#although numpy choose a data type for you, you can specify it yourself
g = np.array([1, 2, 3], dtype=np.float64)
print(g)

h= np.array([1, 2, 3])
print(h.dtype) #gives the data type of the array

print("----------------------------------------------------------------------------------------")

#reshaping an array , You can use -1 to let NumPy calculate one dimension automatically.
i = np.arange(12) #creates a 1D array with 12 elements
print("Original array i:", i)
i_reshaped = i.reshape(3, 4) #reshapes the array to 3 rows and 4 columns
print("Reshaped array i_reshaped:\n", i_reshaped)

print("----------------------------------------------------------------------------------------")

#vectorization: performing operations on entire arrays without explicitly writing Python loops.
j = np.array([1, 2, 3, 4])
k = j * 2  # Multiplies each element by 2
print("Original array j:", j)
print("Array k after vectorized operation (j * 2):", k)

print("----------------------------------------------------------------------------------------")

#broadcasting: allows NumPy to perform operations on arrays of different shapes. For example, adding a scalar to an array.
l = np.array([[1, 2, 3], [4, 5, 6]])
m = l + 10  # Adds 10 to each element of the 2D array
print("Original array l:\n", l)
print("Array m after broadcasting (l + 10):\n", m)

print("----------------------------------------------------------------------------------------")

n= np.array([[1, 2], [3, 4], [5, 6]])
o = np.array([10, 20])  # 1D array
p = n + o  # Broadcasting adds the 1D array to each row of the 2D array
print("Original array n:\n", n)
print("Array o:\n", o)
print("Array p after broadcasting (n + o):\n", p)

print("----------------------------------------------------------------------------------------")

#element wise multipication of two arrays
q = np.array([[1, 2], [3, 4]])
r = np.array([[5, 6], [7, 8]])
s = q * r  # Element-wise multiplication
print("Array q:\n", q)
print("Array r:\n", r)
print("Array s after element-wise multiplication (q * r):\n", s)

print("----------------------------------------------------------------------------------------")

#matrix number multiplication of two arrays
t = np.array([[1, 2], [3, 4]])
u = np.array([[5, 6], [7, 8]])
v = np.dot(t, u)  # or you can use t @ u for matrix multiplication, the rule: (m*n) * (n*p) = (m*p), the innner dimensions must match, the outer dimensions are the result
print("Array t:\n", t)
print("Array u:\n", u)
print("Array v after matrix multiplication (np.dot(t, u)):\n", v)

print("----------------------------------------------------------------------------------------")

#dot product of two 1D arrays
w = np.array([1, 2, 3])
x = np.array([4, 5, 6])
y = np.dot(w, x)  # Dot product of two 1D arrays
print("Array w:", w)
print("Array x:", x)
print("Dot product of w and x (np.dot(w, x)):", y) #(1*4 + 2*5 + 3*6 = 32)

print("----------------------------------------------------------------------------------------")

#random number generation: NumPy provides functions to generate random numbers, which can be useful for simulations, testing, and more.
#Neural networks need random initial weights. NumPy helps generate them.

a1 = np.random.rand(3, 2) # Generates random decimal numbers between 0 (inclusive) and 1 (exclusive), with shape (3, 2)
print("Random decimals:\n", a1)

a2 = np.random.randint(0, 10, size=(3, 2)) # Generates random integers between 0 (inclusive) and 10 (exclusive), size specifies the shape of the output array
print("Random integers:\n", a2)

a3 = np.random.randn(3, 2) # Generates random numbers from a standard normal distribution (mean=0, standard deviation=1, distributon: gaussian normal, value range: -infinite to +infinite, with most values concentrated around the mean)
#Say you want numbers centered around 10 instead of 0: 10 + np.random.randn(5)
print("Standard normal distribution:\n", a3)

np.random.seed(42) # Sets the random seed so that the same sequence of random numbers is generated every time
a4 = np.random.rand(3, 2) # Generates random decimal numbers whose values are reproducible because of the seed
print("Reproducible random numbers:\n", a4)

a5 = np.random.choice([1, 2, 3, 4, 5], size=(3, 2)) # Randomly selects elements from the given list and arranges them into a (3, 2) array
print("Random choices:\n", a5)

print("----------------------------------------------------------------------------------------")

#aggregate functions: NumPy provides a variety of aggregate functions that allow you to compute summary statistics and perform operations on arrays. These functions are optimized for performance and can be applied to entire arrays or along specific axes.
b1=np.array([10,20,30,40,50])
print("Original array b1:", b1)
print("Sum of b1:", np.sum(b1)) #sums all the elements in the array
print("Mean of b1:", np.mean(b1)) #calculates the average
print("Median of b1:", np.median(b1)) #finds the middle value
print("Standard deviation of b1:", np.std(b1)) #measures the amount of variation or dispersion of the elements, std=sqrt(variance)
print("Variance of b1:", np.var(b1)) #calculates the average of the squared differences from the mean
print("Minimum value in b1:", np.min(b1)) #finds the smallest element
print("Maximum value in b1:", np.max(b1)) #finds the largest element
print("Index of minimum value in b1:", np.argmin(b1)) #finds the index of the smallest element
print("Index of maximum value in b1:", np.argmax(b1)) #finds the index of the largest element

b2=np.array([[1,2,3],[4,5,6]])
print("Original 2D array b2:\n", b2)
print("Sum of b2 along axis 0 (columns):", np.sum(b2, axis=0)) #sums the elements along the columns
print("Sum of b2 along axis 1 (rows):", np.sum(b2, axis=1)) #sums the elements along the rows
print("Mean of b2 along axis 0 (columns):", np.mean(b2, axis=0)) #calculates the average along the columns
print("Mean of b2 along axis 1 (rows):", np.mean(b2, axis=1)) #calculates the average along the rows
#rest of the aggregate functions can also be applied along specific axes in a similar manner.

print("----------------------------------------------------------------------------------------")

#boolean masking
c1 = np.array([10, 20, 30, 40, 50])
mask = c1 > 25  # Creates a boolean mask where elements greater than 25
print("Original array c1:", c1)
print("Boolean mask (c1 > 25):", mask)
filtered_c1 = c1[mask]  # Applies the mask to filter elements
print("Filtered array (elements > 25):", filtered_c1)