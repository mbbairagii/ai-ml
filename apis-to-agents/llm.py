#Entire flow: Load credentials → Create API client → Select model → Send prompt with configuration → Receive response → Extract text.
import os  #os is a built-in Python module that allows your program to interact with the operating system. Here, we're using it to access environment variables, such as API keys and model names.
import httpx  # Handles HTTP communication and network errors
from dotenv import load_dotenv  # Load variables from .env
from google import genai  # Google's SDK for interacting with Gemini
from google.genai import types, errors # Configuration classes for Gemini

# Load environment variables
load_dotenv()

# Get credentials without raising KeyError if missing
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL")

# Store the client for reuse across requests
client = None


def ask(history, temperature=0.7, system_instruction=None):

    global client

    # Check whether the API key exists
    if not API_KEY:
        return {"error": "GEMINI_API_KEY is missing from .env"}

    # Check whether the model name exists
    if not MODEL:
        return {"error": "GEMINI_MODEL is missing from .env"}

    try:

        # Create the client only once
        if client is None:
            client = genai.Client(api_key=API_KEY)

        # Send the request to Gemini
        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=1024
            )
        )

        # Extract token usage
        usage = response.usage_metadata

        # Return the answer and token counts
        return {
            "text": response.text,
            "content": response.candidates[0].content, #Why not just return the text?Because the original content can also contain thought signatures and other metadata. Preserving the complete model message is a better approach, especially when we start implementing tool calling.Your existing exception handlers remain unchanged.
            "input_tokens": (usage.prompt_token_count or 0) if usage else 0,
            "output_tokens": (usage.candidates_token_count or 0) if usage else 0,
            "total_tokens": (usage.total_token_count or 0) if usage else 0
        }

    # Handle errors returned by the Gemini API
    except errors.APIError as e:

        if e.code == 400:
            return {"error": "Invalid request or API key."}

        elif e.code == 401:
            return {"error": "Invalid authentication credentials."}

        elif e.code == 403:
            return {"error": "Permission denied. Check your API key."}

        elif e.code == 404:
            return {"error": "Model not found or unavailable."}

        elif e.code == 429:
            return {"error": "Rate limit or quota exceeded. Try again later."}

        elif e.code == 500:
            return {"error": "Gemini internal server error."}

        elif e.code == 503:
            return {"error": "Gemini is temporarily unavailable."}

        else:
            return {"error": f"API error: {e.code}"}

    # Handle slow or timed-out requests
    except httpx.TimeoutException:
        return {"error": "Request timed out. Please try again."}

    # Handle internet and network failures
    except httpx.RequestError:
        return {"error": "Network error. Check your internet connection."}

    # Handle any other unexpected error
    except Exception as e:
        return {"error": f"Unexpected error: {type(e).__name__}"}


def ask_structured(prompt, schema):

    global client

    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing")

    if not MODEL:
        raise ValueError("GEMINI_MODEL is missing")

    # Initialize the client if it doesn't exist
    if client is None:
        client = genai.Client(api_key=API_KEY)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema()
        )
    )

    # Check whether a response was generated
    if not response.text:
        raise ValueError("Empty model response")

    # Parse and validate the generated JSON
    return schema.model_validate_json(response.text)