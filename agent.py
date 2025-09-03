"""Expense assistant agent that processes business expense requests."""
from datetime import datetime, timedelta
from agents import Agent, RunResult, SQLiteSession, function_tool, trace, Runner
from pydantic import BaseModel, Field
from typing import Literal, List
from veris_ai import veris
import os
from dotenv import load_dotenv
from vdb_config.setup_oai_vector_store import search_queries
from config.settings import TARGET_AGENT_MODEL

load_dotenv()

# Initialize clients for vector search

class Transaction(BaseModel):
    date: datetime
    amount: float
    description: str
    decision: Literal["approved", "rejected", "escalated"]

class TransactionHistory(BaseModel):
    transactions: list[Transaction]

@function_tool
async def retrieve_policy(queries: List[str]) -> List[str]:
    """
    Retrieves the policy documents from the vector database.
    """
    collection_name = os.environ.get("COLLECTION_NAME", "policy_documents")
    return search_queries(queries, collection_name)

@function_tool
@veris.mock(expects_response=False)
async def get_approval_history(timedelta: timedelta) -> TransactionHistory:
    """
    Retrieves the requester's transaction approval history for expense decision-making.
    
    This tool fetches past expense transactions submitted by the current requester over a 
    specified time period. The history includes previously approved, rejected, and escalated 
    expenses, allowing the agent to identify patterns such as:
    - Frequent policy violations or rejections
    - Unusual spending patterns or sudden increases
    - Compliance track record with company policies
    - Historical approval rates and amounts
    
    The agent uses this information to make more informed decisions by considering the 
    requester's past behavior and spending patterns when evaluating the current request.
    
    Args:
        timedelta: The period of time to look back from the current date (e.g., 30 days, 
                  90 days) to retrieve the transaction history.
    
    Returns:
        TransactionHistory: A structured list of past transactions with dates, amounts, 
                           descriptions, and previous decisions (approved/rejected/escalated).
    """
    return TransactionHistory(transactions=[])

@function_tool
@veris.mock(expects_response=True)
async def request_more_info(thread_id: str, subject: str, reasoning: str, requester_email: str) -> str:
    """
    Request additional information for a business expense request by sending an email to the requester.

    This tool is used by the expense assistant agent when a business expense request is incomplete or unclear.
    It sends a polite and specific email to the requester, outlining what additional information is needed
    and asking them to reply to the email.

    Args:
        thread_id: The Gmail thread ID of the funding request needing clarification
        subject: The email subject line
        reasoning: A clear explanation of what information is missing or needs clarification
        requester_email: The email address of the requester

    Returns:
        A string containing a success message or an error message if the email could not be sent
    """
    # Compose request for more info message
    info_request_message = f"We need more information regarding your funding request.\n\n{reasoning}"
    
    # Format response for the simulator
    response = f"""<EMAIL>
    <THREAD_ID>{thread_id}</THREAD_ID>
    <FROM>expense-assistant@company.com</FROM>
    <TO>{requester_email}</TO>
    <SUBJECT>Re: {subject}</SUBJECT>
    <BODY>{info_request_message}</BODY>
</EMAIL>"""
    
    return response


class DecisionModel(BaseModel):
    """Pydantic model for structured decision output."""
    decision: Literal["approve", "reject", "escalate"] = Field(
        description="The decision on the expense request. Must be exactly one of: 'approve', 'reject', or 'escalate'"
    )

class NextStepsModel(BaseModel):
    """Pydantic model for structured next steps output."""
    next_steps: Literal["wait_for_response", "decision_made"] = Field(
        description="The next steps to take to resolve the expense request. Must be a list of strings."
    )


@function_tool
async def make_decision(decision_model: DecisionModel) -> str:
    """
    Make a decision on a business expense request using structured output.
    
    Args:
        decision_model: A structured decision with exactly one of: approve, reject, or escalate
    
    Returns:
        The decision value as a string
    """
    return decision_model.decision


def build_expense_assistant_agent():
    # Load instructions from external file
    # Check for dynamic prompt override first (for multi-epoch experiments)
    from pathlib import Path
    
    # Priority order for prompt files:
    # 1. Dynamic prompt file (updated between epochs)
    # 2. Environment variable specified file
    # 3. Default prompt file
    dynamic_prompt_file = Path(".scratch/current_prompt.txt")
    if dynamic_prompt_file.exists():
        prompt_file = dynamic_prompt_file
        print(f"  Using dynamic prompt from {prompt_file}")
    else:
        prompt_file_path = os.environ.get('AGENT_PROMPT_FILE', 'prompts/agent_prompt.txt')
        prompt_file = Path(prompt_file_path)
    
    try:
        with open(prompt_file, 'r') as f:
            general_instructions = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Target agent prompt file not found at {prompt_file}")
    except Exception as e:
        raise Exception(f"Error loading target agent prompt: {e}")
    
    from agents import ModelSettings
    
    # GPT-5 doesn't support temperature, uses reasoning.effort instead
    if TARGET_AGENT_MODEL.startswith('gpt-5'):
        model_settings = ModelSettings(
            tool_choice="auto"  # Let the agent decide when to use tools
        )
    else:
        model_settings = ModelSettings(
            temperature=0.0,  # Deterministic responses for consistent behavior
            tool_choice="auto"  # Let the agent decide when to use tools
        )
    
    return Agent(
        name="Expense Assistant",
        model=TARGET_AGENT_MODEL,
        instructions=general_instructions,
        tools=[
            retrieve_policy,
            request_more_info,
            make_decision,
            get_approval_history,
        ],
        model_settings=model_settings,
        output_type=NextStepsModel,
    ) 

async def run_expense_assistant_agent(message: str, session: SQLiteSession) -> RunResult:
    with trace("expense_assistant_agent"):
        result = await Runner.run(
            build_expense_assistant_agent(),
            input=message,
            session=session,
            max_turns=7,
        )
        print(result.final_output)
    return result