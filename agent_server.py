"""FastAPI server for the Expense Assistant agent."""

import asyncio
import os

from agents import SQLiteSession
from fastapi import FastAPI, BackgroundTasks
from openai.types.responses import EasyInputMessage
from pydantic import BaseModel, Field

from dotenv import load_dotenv
from veris_ai import veris

from agent import run_expense_assistant_agent
import uvicorn
from pathlib import Path
from config.settings import get_db_path

load_dotenv()

# Ensure VERIS_ENDPOINT_URL is set if not already provided
if "VERIS_ENDPOINT_URL" not in os.environ:
    simulator_url = f"http://localhost:{os.environ.get('SIMULATOR_PORT', '8889')}"
    os.environ["VERIS_ENDPOINT_URL"] = simulator_url  # SDK will append /api/v2/tool_mock

app = FastAPI()

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "expense_assistant"}

class EmailRequest(BaseModel):
    sender: str = Field(description="The sender of the email")
    subject: str = Field(description="The subject of the email")
    body: str = Field(description="The body of the email")
    thread_id: str = Field(description="The thread id of the email")

@app.post("/email_agent")
async def process_message(request: EmailRequest, background_tasks: BackgroundTasks):
    """Process a message from the simulation."""
    # Run request in the background
    message = f"""
<EMAIL>
    <THREAD_ID>{request.thread_id}</THREAD_ID>
    <FROM>{request.sender}</FROM>
    <SUBJECT>{request.subject}</SUBJECT>
    <BODY>{request.body}</BODY>
</EMAIL>
    """
    veris.set_session_id(request.thread_id)
    session = SQLiteSession(request.thread_id, str(get_db_path(request.thread_id)))
    
    async def run_with_error_handling():
        try:
            result = await run_expense_assistant_agent(message, session)
            print(f"[Agent] Processed message for session {request.thread_id}")
        except Exception as e:
            print(f"[Agent] ERROR in session {request.thread_id}: {e}")
            import traceback
            traceback.print_exc()
    
    # Use FastAPI's BackgroundTasks which properly manages async tasks
    background_tasks.add_task(run_with_error_handling)
    return {"status": "processing"}

@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get the session for a given session id."""
    session = SQLiteSession(session_id, str(get_db_path(session_id)))
    return await session.get_items()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("TARGET_AGENT_PORT", "8888")))