import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="Hamza Codes AI", version="1.0.0")
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=30000)

class ChatRequest(BaseModel):
    provider: Literal["openai", "anthropic", "google"]
    model: str = Field(min_length=1, max_length=120)
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)

@app.get("/api/health")
async def health():
    return {"ok": True, "app": "Hamza Codes"}

@app.post("/api/chat")
async def chat(body: ChatRequest):
    conversation = [m.model_dump() for m in body.messages]
    system_prompt = (
        "You are Hamza Codes, a helpful, accurate AI assistant. "
        "Reply in the user's language. Format code clearly and explain it when useful."
    )

    try:
        if body.provider == "openai":
            from openai import AsyncOpenAI
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                raise HTTPException(503, "أضف OPENAI_API_KEY إلى ملف .env أولاً.")
            client = AsyncOpenAI(api_key=key)
            result = await client.chat.completions.create(
                model=body.model,
                messages=[{"role": "system", "content": system_prompt}] + conversation,
                temperature=0.7,
            )
            answer = result.choices[0].message.content or ""

        elif body.provider == "anthropic":
            from anthropic import AsyncAnthropic
            key = os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise HTTPException(503, "أضف ANTHROPIC_API_KEY إلى ملف .env أولاً.")
            client = AsyncAnthropic(api_key=key)
            result = await client.messages.create(
                model=body.model,
                max_tokens=4096,
                system=system_prompt,
                messages=conversation,
            )
            answer = "".join(
                block.text for block in result.content if getattr(block, "type", "") == "text"
            )

        else:
            from google import genai
            key = os.getenv("GOOGLE_API_KEY")
            if not key:
                raise HTTPException(503, "أضف GOOGLE_API_KEY إلى ملف .env أولاً.")
            client = genai.Client(api_key=key)
            history = []
            for item in conversation:
                role = "user" if item["role"] == "user" else "model"
                history.append({"role": role, "parts": [{"text": item["content"]}]})
            response = await client.aio.models.generate_content(
                model=body.model,
                contents=history,
                config={"system_instruction": system_prompt, "temperature": 0.7},
            )
            answer = response.text or ""

        return {"answer": answer}
    except HTTPException:
        raise
    except Exception as exc:
        # Keep provider details out of the browser; log the full error on the server.
        print(f"Provider error ({body.provider}): {type(exc).__name__}: {exc}")
        raise HTTPException(502, "تعذر الحصول على رد من مزود الذكاء الاصطناعي. تحقق من المفتاح واسم النموذج ثم حاول مجددًا.")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")
