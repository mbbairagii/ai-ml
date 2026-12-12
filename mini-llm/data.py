import urllib.request      #lets python download files from the internet
from pathlib import Path    #provides a convenient way to work with file and file folders
import torch                #pytorch, our deep learning framework


# --------------------------------
# 1. Download the dataset
# --------------------------------
 
DATA_DIR = Path("shakespeare_data")              #represents a folder named shakespeare_data in our project
DATA_DIR.mkdir(exist_ok=True)        #mkdir() creates that folder, exist_ok=True means ppython wont throw an error if folder alreasy exists

DATA_PATH = DATA_DIR / "shakespeare.txt"

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if not DATA_PATH.exists():
    print("Downloading Tiny Shakespeare...")
    urllib.request.urlretrieve(URL, DATA_PATH)       #downloads the files from the url and saves it at DATA_PATH
    print("Download complete!")

# Read the entire dataset
text = DATA_PATH.read_text(encoding="utf-8")         #This reads the entire file into a Python string called text.

print("Dataset loaded!")
print("Total characters:", len(text))


# --------------------------------
# 2. Build character vocabulary
# --------------------------------

chars = sorted(set(text))                            #creates a sorted list of every unique character in our dataset.

vocab_size = len(chars)      #the vocabulary will contain all the unique characters found in the text, including uppercase letters, lowercase letters, punctuation, spaces and newline characters.

char_to_idx = {char: i for i, char in enumerate(chars)}        
#assign each character a unique integer.
# This is a Python dictionary comprehension.
# Let's understand enumerate() first.
# chars = ['a', 'b', 'n']
# list(enumerate(chars))
# Result:[(0, 'a'), (1, 'b'), (2, 'n')]

#We also create the reverse mapping:
# idx_to_char = {
#     0: 'a',
#     1: 'b',
#     2: 'n'
# }
idx_to_char = {i: char for i, char in enumerate(chars)}

print("Vocabulary size:", vocab_size)


# --------------------------------
# 3. Encoder and decoder
# --------------------------------

#This function accepts a string and converts each character into its corresponding ID.
def encode(s):
    return [char_to_idx[c] for c in s]


#This takes IDs, looks up their corresponding characters, and joins them into one string.
def decode(ids):
    return "".join([idx_to_char[i] for i in ids])


# --------------------------------
# 4. Convert text into tensor
# --------------------------------

data = torch.tensor(encode(text), dtype=torch.long)


# --------------------------------
# 5. Train / validation split
# --------------------------------

n = int(0.9 * len(data))         #Multiplying by 0.9 calculates 90%.

train_data = data[:n]            #90/10 split: 90% traning data, 10% validation data
val_data = data[n:]

print("Training characters:", len(train_data))
print("Validation characters:", len(val_data))
# Training data: The model learns from this data. Its weights are adjusted based on its prediction errors.
# Validation data: We use this data to evaluate how well the model performs on text it wasn't trained on.


# --------------------------------
# 6. Quick test
# --------------------------------

sample = "ROMEO:"

encoded = encode(sample)
decoded = decode(encoded)

print("\nOriginal:", sample)
print("Encoded:", encoded)
print("Decoded:", decoded)


# --------------------------------
# 7. Create training batches
# --------------------------------
# We have the entire dataset, but we won't feed the entire Shakespeare text into the model at once.
# Instead, we'll give it small chunks called batches.
#(B,S)=(64,256), B=batch size, S=seq length
# batch_size = 64: The model processes 64 sequences in one training step.
# context_length = 256: Each sequence contains 256 characters.

def get_batch(split, batch_size, context_length):        #split: Whether we want training or validation data.
    d=train_data if split=="train" else val_data
    ix=torch.randint(len(d)-context_length, (batch_size,))    #randomly select starting pos
    #x = What we give the model.
    x=torch.stack([d[i:i+context_length] for i in ix])        #torch.stack() combines all four extracted sequences into one 2D tensor.
    #y = What we expect the model to predict.
    # example: x=['h','e','l','l'] then y=correct ans=['e','l','l','o'] for next char gen
    y = torch.stack([d[i + 1:i + context_length + 1] for i in ix])

    return x,y



# --------------------------------
# 8. Test above
# --------------------------------
#if __name__ == "__main__": means this test code runs when you execute python data.py directly. 
# It won't run merely because another Python file imports data.py.
if __name__ == "__main__":

    xb, yb = get_batch(
        split="train",
        batch_size=4,
        context_length=8
    )

    print("\nInput shape:", xb.shape)
    print("Target shape:", yb.shape)

    print("\nInput:", decode(xb[0].tolist()))
    print("Target:", decode(yb[0].tolist()))

