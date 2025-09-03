"""Simulation orchestrator for testing the expense assistant agent."""

import asyncio
import json
import os
from typing import Dict
from uuid import uuid4
from agents import Agent, Runner, SQLiteSession, function_tool
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
import requests
from dotenv import load_dotenv
from config.settings import SIMULATOR_MODEL, get_db_path
from prompts.prompt_loader import load_orchestrator_instructions, load_tool_agent_instructions, load_user_response_prompt, load_tool_call_description_prompt

# Load environment variables
load_dotenv()


class ParameterInfo(BaseModel):
    """Parameter with value and type information."""
    value: str
    type: str

class ToolCallData(BaseModel):
    """The tool call nested inside veris.mock requests."""
    function_name: str
    parameters: Dict[str, ParameterInfo]
    return_type: str
    docstring: str
    
    @field_validator('parameters', mode='before')
    @classmethod
    def normalize_parameters(cls, v):
        """Normalize parameters to ParameterInfo format."""
        if not isinstance(v, dict):
            return v
        
        normalized = {}
        for key, value in v.items():
            if isinstance(value, dict) and 'value' in value:
                # Already in correct format
                normalized[key] = value
            else:
                # Wrap bare values
                normalized[key] = {
                    'value': str(value),
                    'type': str(type(value).__name__)
                }
        return normalized

@function_tool
def message_agent(thread_id: str, from_address: str, subject: str, body: str):
    """Sends a message to the agent."""
    print(f"Sending message to {from_address} with subject {subject} and body {body} using session {thread_id}")
    target_agent_url = f"http://localhost:{os.environ.get('TARGET_AGENT_PORT', '8888')}"
    response = requests.post(f"{target_agent_url}/email_agent", 
                           json={"sender": from_address, "subject": subject, "body": body, "thread_id": thread_id})
    return response.json()

class MockRequest(BaseModel):
    """Request format from @veris.mock decorated functions."""
    session_id: str
    response_expectation: str
    cache_response: bool
    tool_call: ToolCallData

class ToolResponse(BaseModel):
    return_value: str



class SimulationOutput(BaseModel):
    simulation_completed: bool

orchestrator_agent = Agent(
    name="Simulation Orchestrator",
    model=SIMULATOR_MODEL,
    tools=[message_agent],
    output_type=SimulationOutput,
    instructions=load_orchestrator_instructions()
)


def build_tool_agent():
    return Agent(
        name="Tool Agent",
        model="gpt-5-nano",
        instructions=load_tool_agent_instructions()
    )


app = FastAPI(title="Simulation API")

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "simulator"}

class SimulationRequest(BaseModel):
    scenario: str
    message: str

@app.post("/simulations")
async def run_simulation(simulation_request: SimulationRequest):
    simulation_id = str(uuid4())
    session_id = f"simulation_{simulation_id}"
    session = SQLiteSession(session_id, str(get_db_path(session_id)))
    asyncio.create_task(Runner.run(orchestrator_agent, input=f"""
    <scenario>
    {simulation_request.scenario}
    </scenario>
    <first_message>
    {simulation_request.message}
    </first_message>
    <session_id>{simulation_id}</session_id>
    """, session=session))
    return {"simulation_id": simulation_id}


async def generate_follow_up(session_id: str, reasoning: str):
    """Generate and send a follow-up message to continue the conversation."""
    # Wait a bit to simulate user thinking time
    
    print(f"[Simulator] Generating follow-up for session {session_id}")
    
    # Check if we've already sent too many follow-ups (prevent infinite loops)
    # Note: session_id here is the raw UUID from the agent
    prefixed_session_id = f"simulation_{session_id}"
    session = SQLiteSession(prefixed_session_id, str(get_db_path(prefixed_session_id)))
    items = await session.get_items()
    follow_up_count = sum(1 for item in items if isinstance(item, dict) and item.get('role') == 'user') - 1  # Subtract initial message
    
    if follow_up_count >= 3:
        print(f"[Simulator] Max follow-ups reached for session {session_id}, stopping")
        return
    
    follow_up_message = await generate_user_response(session_id, reasoning)
    
    print(f"[Simulator] Sending follow-up message: {follow_up_message[:100]}...")
    
    await Runner.run(orchestrator_agent, input=f"""
    send an email to the target agent in the same thread as the previous message with the following content:
    {follow_up_message}
    """, session=session)

async def generate_user_response(session_id: str, reasoning: str) -> str:
    """Generate a realistic user response using LLM based on what information was requested."""
    # Create a session for the response generation
    # Note: session_id here is the raw UUID from the agent
    response_session_id = f"simulation_{session_id}"
    response_session = SQLiteSession(response_session_id, str(get_db_path(response_session_id)))

    items = await response_session.get_items()
    conversation_history = "\n".join([f"{item['role']}: {item['content']}" for item in items if item.get('role')])
    prompt = load_user_response_prompt(conversation_history, reasoning)
    print(f"Generating user response for session {session_id}")
    result = await Runner.run(
        Agent("Persona Agent", model="gpt-5-nano"),
        input=prompt,
        max_turns=1
    )
    print(f"User response for session {session_id}: {result.final_output}")
    return str(result.final_output)
    

@app.post("/tool")
async def tool_mock_old(request: MockRequest) -> ToolResponse:
    """Mock tool endpoint for @veris.mock decorated functions (old path for compatibility)."""
    return await tool_mock(request)


@app.post("/api/v2/tool_mock")
async def tool_mock(request: MockRequest):
    """Mock tool endpoint for @veris.mock decorated functions."""
    tool_call = request.tool_call
    print(f"Tool mock received: {tool_call.function_name} from session {request.session_id}")
    if tool_call.function_name == "make_decision":
        print(f"Made decision for session {request.session_id}: {tool_call.parameters}")
        return ToolResponse(return_value="decision made")
    
    # Use the session_id from the request
    session_id = f"simulation_{request.session_id}"
    
    session = SQLiteSession(session_id, str(get_db_path(session_id)))
    
    # Get the current state of the session
    context = await session.get_items()

    # If this is request_more_info, schedule a follow-up message
    if tool_call.function_name == "request_more_info":
        asyncio.create_task(generate_follow_up(request.session_id, tool_call.parameters["reasoning"].value))
        return "success"
      
    
    # Format the current tool call for the orchestrator
    tool_call_description = load_tool_call_description_prompt(
        function_name=tool_call.function_name,
        docstring=tool_call.docstring,
        parameters=json.dumps({k: v.value for k, v in tool_call.parameters.items()}, indent=2),
        return_type=tool_call.return_type,
        context=context
    )    # Run the orchestrator to get a response
    result = await Runner.run(
        build_tool_agent(),
        input=tool_call_description,
    )
    print(f"Mock tool result for {tool_call.function_name}: {result.final_output}")
    # Determine if we expect a response based on the function name

    await session.add_items([
        {
            "role": "user",
            "content": f"""
            Target Agent called the tool mocker with the following parameters: {tool_call.model_dump_json()}
            Tool mocker responded with: {result.final_output}
            """
        }
    ])
       
    return result.final_output


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SIMULATOR_PORT", "8889")))