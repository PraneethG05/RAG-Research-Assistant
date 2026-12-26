import os
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

print("Models your key can use:")
for m in client.models.list():
    if "generateContent" in (m.supported_actions or []):
        print("  ", m.name)

model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
print(f"\nTrying {model} ...", flush=True)
try:
    r = client.models.generate_content(model=model, contents="Say hello")
    print("OK:", r.text)
except Exception as e:
    print("ERROR:", e)
