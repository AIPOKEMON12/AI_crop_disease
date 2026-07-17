from google import genai

client = genai.Client(api_key="AIzaSyBKzaUY5TpQNnqQVPEJeq1Th7OOvzw8C3w")

response = client.models.generate_content(
    model="models/gemini-2.5-flash",
    contents="What is a fungicide?"
)

print(response.text)
