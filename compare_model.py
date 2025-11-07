from openai import OpenAI
import requests
import json

# === Configuration ===
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"           # make sure you've pulled it: ollama pull llama3.2
OPENAI_MODEL = "gpt-4o-mini"        # or "gpt-3.5-turbo"
TEMPERATURE = 0.7
MAX_TOKENS = 150

# === User prompt ===
prompt = input("Enter your prompt: ")

# === LLaMA (Ollama) generation ===
ollama_payload = {
    "model": OLLAMA_MODEL,
    "prompt": prompt,
    "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
    "stream": False
}
ollama_response = requests.post(OLLAMA_URL, json=ollama_payload)
llama_text = ollama_response.json().get("response", "")

# === OpenAI generation ===
client = OpenAI(api_key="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")  # Replace with your actual API key
openai_response = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=[{"role": "user", "content": prompt}],
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS
)
openai_text = openai_response.choices[0].message.content

# === Print comparison ===
print("\n--- LLaMA (Ollama) ---\n")
print(llama_text)

print("\n--- OpenAI ---\n")
print(openai_text)

# === Optional: Save to file ===
data = {
    "prompt": prompt,
    "llama_text": llama_text,
    "openai_text": openai_text
}
with open("compare_outputs.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("\nResponses saved to compare_outputs.json ✅")
