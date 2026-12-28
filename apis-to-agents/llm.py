#Entire flow: Load credentials → Create API client → Select model → Send prompt with configuration → Receive response → Extract text.
import os  #os is a built-in Python module that allows your program to interact with the operating system. Here, we're using it to access environment variables, such as API keys and model names.
from dotenv import load_dotenv  # Load variables from .env
from google import genai  # Google's SDK for interacting with Gemini
from google.genai import types  # Configuration classes for Gemini

# Load environment variables from the .env file
load_dotenv()

# Create a client to communicate with Gemini using the API key
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# Get the model name from environment variables
MODEL = os.environ["GEMINI_MODEL"]


# Reusable function to send a prompt to the LLM
def ask(prompt, temperature=0.7, system_instruction=None):

    # Send an API request to Gemini and wait for its response
    response = client.models.generate_content(
        model=MODEL,       # Which LLM to use
        contents=prompt,   # Input sent to the LLM

        # Configure how the LLM generates its response
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,  # Optional instructions for the LLM
            temperature=temperature,  # Controls randomness
            max_output_tokens=1024     # Limits generated tokens
        )
    )

    usage = response.usage_metadata

    # Extract and return only the generated text
    return{
        "text":response.text,
        "input_tokens":usage.prompt_token_count or 0,
        "output_tokens":usage.candidates_token_count or 0,
        "total_tokens":usage.total_token_count or 0
    }