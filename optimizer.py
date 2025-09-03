#!/usr/bin/env python3
"""
Optimizer module for improving agent prompts based on evaluation results.
Separated from evaluation to maintain clear separation of concerns.
"""

import json
from typing import List, Dict
from openai import AsyncOpenAI
from config.settings import EVALUATOR_MODEL
from prompts.prompt_loader import load_improvement_prompt


class PromptOptimizer:
    """Handles prompt optimization based on evaluation results.
    
    This class is responsible for the optimization phase of the experiment,
    generating improved prompts based on evaluation feedback.
    """
    
    def __init__(self, model: str = None):
        self.model = model or EVALUATOR_MODEL
    
    async def optimize(self, current_prompt: str, evaluations: List[Dict], simulations: List[Dict]) -> str:
        """Generate an improved prompt based on evaluation results.
        
        Args:
            current_prompt: The current agent prompt to improve
            evaluations: List of evaluation results from the evaluation phase
            simulations: List of simulation results from the rollout phase
        
        Returns:
            The improved prompt text, or the original if optimization fails
        """
        client = AsyncOpenAI()
        
        # Calculate percentage correct
        correct_count = sum(1 for e in evaluations if e.get('correct', False))
        percentage_correct = (correct_count / len(evaluations)) * 100 if evaluations else 0
        
        # Collect evaluation details including labels and reasoning
        evaluation_details = []
        for eval in evaluations:
            detail = {
                'correct': eval.get('correct', False),
                'predicted_label': eval.get('predicted_label', 'NO_DECISION'),
                'true_label': eval.get('true_label', 'unknown'),
                'reasoning': eval.get('reasoning', 'No reasoning provided')
            }
            evaluation_details.append(detail)
        
        improvement_prompt = load_improvement_prompt(
            current_prompt=current_prompt,
            percentage_correct=percentage_correct,
            total_evaluations=len(evaluations),
            evaluation_feedback=json.dumps(evaluation_details, indent=2)
        )
        
        try:
            # Use standard chat completion for prompt improvement
            response = await client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that improves AI agent prompts based on evaluation feedback. Always provide the complete improved prompt text."},
                    {"role": "user", "content": improvement_prompt}
                ]
            )
            
            # Extract and validate the response
            message = response.choices[0].message
            
            # Check for content
            if not message.content:
                print(f"  [WARNING] No content in prompt improvement response, using original")
                return current_prompt
            
            improved = message.content.strip()
            
            # Validate the response is substantial (not just whitespace or too short)
            if len(improved) < 100:  # Sanity check - prompts should be longer than 100 chars
                print(f"  [WARNING] Generated prompt too short ({len(improved)} chars), using original")
                return current_prompt
            
            return improved
            
        except Exception as e:
            print(f"  [WARNING] Failed to generate improved prompt: {e}")
            return current_prompt  # Return original if generation fails