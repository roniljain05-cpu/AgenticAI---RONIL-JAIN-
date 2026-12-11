
import asyncio
import json
import os
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv(Path(__file__).with_name(".env"))

app = FastAPI(title="AI Research Assistant")

# Configure allowed frontend origins
origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

allowed_origins = []

for origin in origins:
    origin = origin.strip().rstrip("/")

    if origin and not origin.startswith(("http://", "https://")):
        origin = f"https://{origin}"

    if origin:
        allowed_origins.append(origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict[str, asyncio.Queue] = {}


class ResearchRequest(BaseModel):
    topic: str


async def ask_llm(role: str, prompt: str) -> str:
    """Call OpenRouter when configured; otherwise return a demo response."""

    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    if openrouter_key:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {openrouter_key}",
                    "HTTP-Referer": "https://agenticai-ronil-jain.onrender.com",
                    "X-Title": "AI Research Assistant",
                },
                json={
                    "model": "openrouter/free",
                    "messages": [
                        {"role": "system", "content": f"You are a {role}."},
                        {"role": "user", "content": prompt},
                    ],
                },
            )

            if response.is_error:
                try:
                    detail = response.json().get("error", {}).get(
                        "message", response.text
                    )
                except ValueError:
                    detail = response.text

                raise RuntimeError(
                    f"OpenRouter API returned HTTP "
                    f"{response.status_code}: {detail[:1000]}"
                )

            answer = (
                response.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content")
            )

            if not answer:
                raise RuntimeError(
                    f"OpenRouter returned no text for the {role} response."
                )

            return answer

    await asyncio.sleep(1.2)
    return f"[Demo {role}] Summary for: {prompt[:80]}..."


async def run_agents(job_id: str, topic: str) -> None:
    q = jobs[job_id]

    async def send(event: str, data: dict) -> None:
        await q.put(
            f"event: {event}\ndata: {json.dumps(data)}\n\n"
        )

    try:
        # 1. Researcher Agent
        await send(
            "agent_update",
            {"id": "researcher", "status": "running"},
        )

        notes = await ask_llm(
            "Researcher",
            f"List key facts and trends about: {topic}",
        )

        await send(
            "agent_update",
            {"id": "researcher", "status": "done"},
        )

        # 2. Analyst Agent
        await send(
            "agent_update",
            {"id": "analyst", "status": "running"},
        )

        analysis = await ask_llm(
            "Analyst",
            f"Analyze opportunities and risks from:\n{notes}",
        )

        await send(
            "agent_update",
            {"id": "analyst", "status": "done"},
        )

        # 3. Writer Agent
        await send(
            "agent_update",
            {"id": "writer", "status": "running"},
        )

        if os.getenv("OPENROUTER_API_KEY"):
            report = await ask_llm(
                "Report Writer",
                f"Write a clean Markdown report on '{topic}' "
                f"using:\n{notes}\n\n{analysis}",
            )
        else:
            report = (
                f"# {topic}\n\n"
                "> *Demo Mode (add OPENROUTER_API_KEY "
                "for live AI responses)*\n\n"
                "## Key Findings\n"
                f"- Rapid adoption and innovation in **{topic}**.\n"
                "- Multi-agent workflows divide complex tasks "
                "into Research, Analysis, and Writing.\n\n"
                "## Conclusion\n"
                f"**{topic}** benefits from clear structure "
                "and real-time observability."
            )

        await send(
            "agent_update",
            {"id": "writer", "status": "done"},
        )

        await send("completed", {"report": report})

    except Exception as e:
        await send(
            "error_event",
            {
                "message": str(e)
                or "Research failed. Check the backend logs."
            },
        )

    finally:
        await q.put(None)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/research")
async def start_research(req: ResearchRequest):
    topic = req.topic.strip()

    if not topic:
        raise HTTPException(
            status_code=400,
            detail="Topic is required",
        )

    job_id = str(uuid.uuid4())
    jobs[job_id] = asyncio.Queue()

    asyncio.create_task(run_agents(job_id, topic))

    return {"job_id": job_id}


@app.get("/api/research/{job_id}/stream")
async def stream_research(job_id: str):
    if job_id not in jobs:
        raise HTTPException(
            status_code=404,
            detail="Job not found",
        )

    async def event_stream():
        q = jobs[job_id]

        try:
            while (msg := await q.get()) is not None:
                yield msg
        finally:
            jobs.pop(job_id, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
    )
