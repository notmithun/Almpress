from flask import Flask, jsonify, render_template, request
from dotenv import load_dotenv
import requests
from typing import Any, Optional
load_dotenv()
import os
import base64

web: Flask = Flask(__name__, static_folder="assets/")
API_KEY = str(os.getenv("HUGGINGFACE_API_KEY"))

@web.route("/")
def index():
    return render_template("index.html")

@web.route("/chat", methods=["POST"]) # type: ignore
def chat():
    data: Optional[dict[Any, None]] = request.json
    if data is None:
        return jsonify({
            "error": "404! Prompt not given!"
        }), 404
    user_input: str = data.get("message", "").strip() # pyright: ignore[reportOptionalMemberAccess]
    if user_input.startswith("/image"):
        prompt: str = user_input[len("/image "):].strip()
        image: dict[str, bytes | Any] = generate_image(prompt, API_KEY)
        try:
            if image["error"]:
                print(f"Error has occured! From `generate_image`:\n\n{image['error']}")
                return jsonify({
                    "type": "error",
                    "error": image["error"]
                }), 500
        except KeyError:
            return jsonify({
                "type": "image",
                "content": image["b64"]
            })
    else:
        text: str | dict[str, Any] = generate_text(user_input, API_KEY)
        try:
            if text["error"]:
                return jsonify({
                    "type": "error",
                    "error": text["error"]
                })
        except KeyError:
            return jsonify({
                "type": "text",
                "content": text
            })
        except TypeError:
            return jsonify({
                "type": "text",
                "content": text
            })



def generate_image(prompt: str, HF_API_KEY: str) -> dict[str, bytes | Any]:
    headers: dict[str, str] = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload: dict[str, str] = {"inputs": prompt}
    res: requests.Response = requests.post("https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3-medium-diffusers", headers=headers, json=payload, timeout=30)
    res.raise_for_status()

    if 'image' in res.headers.get("Content-Type", ""):
        return {
            'img': res.content,
            'b64': base64.b64encode(res.content).decode()
        }
    else:
        return {
            "error": f"Error: response might not be an image! content: {res.content}"
        }

def generate_text(prompt: str, HF_API_KEY: str) -> dict[str, Any]:
    
    headers: dict[str, str] = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload: dict[str, Any] = {
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "model": "deepseek-ai/DeepSeek-V3.1"
}

    print(str(payload))
    
    res: requests.Response = requests.post("https://router.huggingface.co/v1/chat/completions", headers=headers, json=payload, timeout=120)
    if res.status_code == 200:
        return res.json()["choices"][0]["message"]["content"]
    else:
        return {
            "error": f"Error: failed to get text! content: {res.content}"
        }

if __name__ == "__main__":
    print("Version 1.0")
    web.run(port=5009, debug=True)