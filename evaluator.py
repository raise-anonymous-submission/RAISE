#!/usr/bin/env python3
"""
Evaluator module for assessing agent performance in simulations.
Focuses solely on evaluation and scoring of simulation results.
"""

import json
from typing import List, Dict, Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from openai import AsyncOpenAI
from config.settings import EVALUATOR_MODEL
from prompts.prompt_loader import load_evaluation_prompt


class EvaluationResult(BaseModel):
    """Structured output model for evaluation results.
    
    Note: All fields are required for structured outputs.
    The model will always return values for all fields.
    """
    reasoning: str = Field(description="Analysis of what worked well and what didn't in the agent's reasoning, including tool usage and decision-making process")


class Evaluator:
    """Handles LLM-based evaluation of simulation results.
    
    Requirements:
    - Uses structured outputs via client.beta.chat.completions.parse()
    - Model must support structured outputs (gpt-4o-mini, gpt-4o-2024-08-06, or later)
    - Handles refusals and edge cases according to OpenAI best practices
    """
    
    def __init__(self, model: str = None):
        self.model = model or EVALUATOR_MODEL
    
    def check_correctness(self, result: Dict) -> tuple[bool, Optional[str]]:
        """
        Check if the agent's decision matches the expected outcome.
        Returns (is_correct, agent_decision) tuple.
        
        Handles these cases:
        - approve/reject/escalate via make_decision tool
        - Timeouts and failures return (False, None)
        - Validates agent output format
        """
        # Pydantic model for decision validation
        class DecisionArgs(BaseModel):
            decision: Literal["approve", "reject", "escalate"]
        
        # Check for timeout or other failures first
        if not result.get('success', False):
            return False, None  # Timeout or error = incorrect
        
        expected_label = result['scenario']['label'].lower().strip()
        session_data = result.get('session_data', [])
        agent_decision = None
        
        for item in session_data:
            if item.get("type") == "function_call" and item.get("name") == "make_decision":
                # Found THE decision (simulation ends after this)
                args = item.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError) as e:
                        print(f"  [WARNING] Failed to parse arguments: {e}")
                        continue
                
                # Use Pydantic to validate and extract decision
                try:
                    # Expect structured format: {"decision_model": {"decision": "value"}}
                    validated = DecisionArgs(**args["decision_model"])
                    agent_decision = validated.decision
                    break  # There should only be one make_decision call
                except (ValidationError, KeyError) as e:
                    print(f"  [WARNING] Invalid decision format: {e}")
                    continue
        
        # No decision made = incorrect
        if agent_decision is None:
            return False, None
        
        # Check if decision matches expected outcome - MUST BE EXACT
        return agent_decision == expected_label, agent_decision
        
    async def evaluate_single(self, result: Dict) -> Dict:
        """Evaluate a single simulation result using structured outputs."""
        client = AsyncOpenAI()
        
        # Use code-based correctness check
        is_correct, agent_decision = self.check_correctness(result)
        true_label = result['scenario']['label'].lower().strip()
        
        # Prepare evaluation prompt using YAML template
        eval_prompt = load_evaluation_prompt(
            scenario=result['scenario']['scenario'],
            message=result['scenario']['message'],
            label=result['scenario']['label'],
            correctness_status='CORRECT' if is_correct else 'INCORRECT',
            predicted_label=agent_decision if agent_decision else "NO_DECISION",
            true_label=true_label,
            session_data=json.dumps(result.get('session_data', []), indent=2)
        )
        
        try:
            # Use structured output with Pydantic model
            completion = await client.responses.parse(
                model=self.model,
                input=[{"role": "user", "content": eval_prompt}],
                text_format=EvaluationResult
            )
            evaluation_result = completion.output_parsed
            if not evaluation_result:
                print(f"  [WARNING] No parsed result from evaluation")
                return {
                    "simulation_id": result['simulation_id'],
                    "error": "No parsed result",
                    "correct": False
                }
            
            # Convert to dict and add metadata
            evaluation = evaluation_result.model_dump()
            evaluation['simulation_id'] = result['simulation_id']
            evaluation['correct'] = is_correct
            evaluation['predicted_label'] = agent_decision if agent_decision else "NO_DECISION"
            evaluation['true_label'] = true_label
            
            return evaluation
            
        except Exception as e:
            print(f"  [WARNING] Evaluation failed for {result['simulation_id'][:8]}: {e}")
            return {
                "simulation_id": result['simulation_id'],
                "error": str(e),
                "correct": False
            }