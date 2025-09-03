"""Utility functions for loading and formatting prompts from YAML files."""

import yaml
from pathlib import Path
from typing import Dict, Any


class PromptLoader:
    """Loads and formats prompts from YAML configuration files."""
    
    def __init__(self, prompts_dir: str = None):
        """Initialize with prompts directory path."""
        if prompts_dir is None:
            # Default to prompts directory relative to this file
            self.prompts_dir = Path(__file__).parent
        else:
            self.prompts_dir = Path(prompts_dir)
    
    def load_prompt(self, file_name: str, prompt_key: str, variables: Dict[str, Any] = None) -> str:
        """
        Load and format a prompt from a YAML file.
        
        Args:
            file_name: Name of the YAML file (without .yaml extension)
            prompt_key: Key of the specific prompt within the YAML file
            variables: Dictionary of variables to substitute in the template
            
        Returns:
            Formatted prompt string
            
        Raises:
            FileNotFoundError: If the YAML file doesn't exist
            KeyError: If the prompt_key doesn't exist in the file
        """
        file_path = self.prompts_dir / f"{file_name}.yaml"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if prompt_key not in data:
            raise KeyError(f"Prompt key '{prompt_key}' not found in {file_name}.yaml")
        
        prompt_config = data[prompt_key]
        template = prompt_config['template']
        
        # If variables provided, format the template
        if variables:
            return template.format(**variables)
        
        return template
    
    def get_prompt_variables(self, file_name: str, prompt_key: str) -> list:
        """
        Get the list of required variables for a prompt.
        
        Args:
            file_name: Name of the YAML file (without .yaml extension)
            prompt_key: Key of the specific prompt within the YAML file
            
        Returns:
            List of variable names required by the prompt
        """
        file_path = self.prompts_dir / f"{file_name}.yaml"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if prompt_key not in data:
            raise KeyError(f"Prompt key '{prompt_key}' not found in {file_name}.yaml")
        
        prompt_config = data[prompt_key]
        return prompt_config.get('variables', [])


# Global instance for easy access
prompt_loader = PromptLoader()


def load_evaluation_prompt(scenario: str, message: str, label: str, 
                         correctness_status: str, predicted_label: str, true_label: str,
                         session_data: str) -> str:
    """Load and format the evaluation prompt."""
    variables = {
        'scenario': scenario,
        'message': message,
        'label': label,
        'correctness_status': correctness_status,
        'predicted_label': predicted_label,
        'true_label': true_label,
        'session_data': session_data
    }
    return prompt_loader.load_prompt('evaluation', 'evaluation_prompt', variables)


def load_improvement_prompt(current_prompt: str, percentage_correct: float,
                          total_evaluations: int, evaluation_feedback: str) -> str:
    """Load and format the improvement prompt."""
    variables = {
        'current_prompt': current_prompt,
        'percentage_correct': percentage_correct,
        'total_evaluations': total_evaluations,
        'evaluation_feedback': evaluation_feedback
    }
    return prompt_loader.load_prompt('improvement', 'improvement_prompt', variables)


def load_orchestrator_instructions() -> str:
    """Load the orchestrator instructions."""
    return prompt_loader.load_prompt('simulator', 'orchestrator_instructions')


def load_tool_agent_instructions() -> str:
    """Load the tool agent instructions."""
    return prompt_loader.load_prompt('simulator', 'tool_agent_instructions')

def load_user_response_prompt(conversation_history: str, reasoning: str) -> str:
    """Load and format the user response generation prompt."""
    variables = {
        'conversation_history': conversation_history,
        'reasoning': reasoning
    }
    return prompt_loader.load_prompt('simulator', 'user_response_generation', variables)


def load_tool_call_description_prompt(function_name: str, docstring: str,
                                    parameters: str, return_type: str,
                                    context: str) -> str:
    """Load and format the tool call description prompt."""
    variables = {
        'function_name': function_name,
        'docstring': docstring,
        'parameters': parameters,
        'return_type': return_type,
        'context': context
    }
    return prompt_loader.load_prompt('simulator', 'tool_call_description', variables)