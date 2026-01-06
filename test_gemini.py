import os
from google import genai

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

response = client.models.generate_content(
    model="models/gemini-flash-latest",
    contents="Say hello in Hindi"
)

print(response.text)
