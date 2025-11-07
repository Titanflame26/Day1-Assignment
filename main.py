import json
from transformers import pipeline, set_seed
import requests

# Initialize GPT-2
generator = pipeline('text-generation', model='gpt2')
set_seed(42)

def llama_generate(prompt, temperature=0.7, max_new_tokens=60, model="llama3"):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "options": {"temperature": temperature, "num_predict": max_new_tokens},
        "stream": False
    }
    resp = requests.post(url, json=payload)
    resp.raise_for_status()
    return resp.json().get("response", "")

prompt = input("Enter your prompt: ")
temperatures = [0.2, 0.7, 1.0]
results = []

for temp in temperatures:
    # GPT-2 generation
    gpt2_output = generator(
        prompt,
        max_length=60,
        temperature=temp,
        do_sample=True,
        top_p=0.95,
        num_return_sequences=1
    )[0]["generated_text"]
    results.append({
        "backend": "gpt2",
        "temperature": temp,
        "prompt": prompt,
        "text": gpt2_output
    })

    # LLaMA generation
    try:
        llama_output = llama_generate(prompt, temperature=temp)
        results.append({
            "backend": "llama",
            "temperature": temp,
            "prompt": prompt,
            "text": llama_output
        })
    except Exception as e:
        results.append({
            "backend": "llama",
            "temperature": temp,
            "prompt": prompt,
            "error": str(e)
        })

# Save all outputs to a JSON file
with open("outputs.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\n✅ Saved all outputs to outputs.json")
