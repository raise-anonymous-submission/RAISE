#!/usr/bin/env python3
"""
Genetic Algorithm Optimizer for improving agent prompts using population-based evolution.
Alternative to single-prompt optimization for better exploration of prompt space.
"""

import json
import random
import asyncio
from typing import List, Dict, Optional, Tuple
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from config.settings import EVALUATOR_MODEL


class PopulationVariations(BaseModel):
    """Initial population of prompt variations."""
    variations: List[str] = Field(
        description="List of diverse prompt variations for the expense approval agent, each taking a different approach"
    )


class GeneticOptimizer:
    """Genetic Algorithm-based prompt optimizer.
    
    Maintains a population of prompts and evolves them using tournament selection
    and LLM-based crossover to find better performing prompts.
    """
    
    def __init__(self, model: str = None, population_size: int = 10, elite_count: int = 2):
        self.model = model or EVALUATOR_MODEL
        self.population_size = population_size
        self.elite_count = elite_count
        
        # Population management
        self.population: Dict[int, Dict] = {}  # Dict of id -> {prompt: str, fitness: float or None, generation: int}
        self.generation = 0
    
    async def initialize_population(self, base_prompt: str) -> None:
        """Create initial population of prompt variations.
        
        Args:
            base_prompt: The original prompt to create variations from
        """
        print(f"  [GA] Initializing population of {self.population_size} prompts...")
        client = AsyncOpenAI()
        
        # Start with the base prompt
        self.population = {
            0: {'prompt': base_prompt, 'fitness': None, 'generation': 0}
        }
        
        # Generate variations using structured output
        variation_prompt = f"""Given this base prompt for an expense approval agent:

{base_prompt}

Generate {self.population_size - 1} diverse variations that explore different strategies while maintaining the core objective.
Each variation should take a slightly different approach (e.g., more strict, more context-aware, different reasoning style).
Ensure each variation is complete and self-contained."""
        
        try:
            # Use structured output to get variations
            response = await client.responses.parse(
                model=self.model,
                input=[
                    {"role": "system", "content": "You are an expert at creating prompt variations for LLM agents."},
                    {"role": "user", "content": variation_prompt}
                ],
                text_format=PopulationVariations
            )
            
            # Access the parsed output
            parsed_result = response.output_parsed
            if not parsed_result or not parsed_result.variations:
                raise ValueError("No variations returned from structured output")
            
            if len(parsed_result.variations) < self.population_size - 1:
                raise ValueError(f"Insufficient variations: got {len(parsed_result.variations)}, needed {self.population_size - 1}")
            
            # Add variations to population
            for i, variation_prompt in enumerate(parsed_result.variations[:self.population_size - 1]):
                self.population[i + 1] = {
                    'prompt': variation_prompt,
                    'fitness': None,
                    'generation': 0
                }
                
        except Exception as e:
            raise RuntimeError(f"Failed to generate initial population: {e}") from e
        
        print(f"  [GA] Population initialized with {len(self.population)} members")
    
    def get_population(self) -> Dict[int, Dict]:
        """Return the current population for evaluation.
        
        Returns:
            Dict of id -> population member data (prompt, fitness, generation)
        """
        return self.population.copy()
    
    def update_fitness(self, member_id: int, fitness: float, evaluations: List[Dict]) -> None:
        """Update the fitness score and evaluation results for a population member.
        
        Args:
            member_id: The ID of the member to update
            fitness: The fitness score (percentage correct, 0-100)
            evaluations: List of evaluation results with reasoning for each scenario
        """
        assert evaluations, f"Member {member_id} has no evaluations - this should not happen"
        
        if member_id not in self.population:
            raise KeyError(f"Member {member_id} not found in population")
        
        self.population[member_id]['fitness'] = fitness
        self.population[member_id]['evaluations'] = evaluations
        print(f"  [GA] Member {member_id} fitness: {fitness:.1f}%")
    
    def _all_evaluated(self) -> bool:
        """Check if all population members have been evaluated."""
        return all(data['fitness'] is not None for data in self.population.values())
    
    async def evolve(self) -> None:
        """Evolve the population through selection and crossover."""
        if not self._all_evaluated():
            raise RuntimeError("Cannot evolve - not all members evaluated")
        
        # Print generation summary
        print(f"\n  [GA] Generation {self.generation + 1} Complete:")
        # Convert to list format for sorting
        pop_list = [{'id': id, **data} for id, data in self.population.items()]
        sorted_pop = sorted(pop_list, key=lambda x: x['fitness'], reverse=True)
        print(f"    Best:  {sorted_pop[0]['fitness']:.1f}% (Member {sorted_pop[0]['id']})")
        avg_fitness = sum(data['fitness'] for data in self.population.values()) / len(self.population)
        print(f"    Avg:   {avg_fitness:.1f}%")
        print(f"    Worst: {sorted_pop[-1]['fitness']:.1f}% (Member {sorted_pop[-1]['id']})")
        
        # Evolution: keep elite and generate offspring
        print(f"\n  [GA] Evolving to Generation {self.generation + 2}...")
        
        # Keep elite members
        elite = sorted_pop[:self.elite_count]
        print(f"    Keeping elite members: {', '.join(str(m['id']) for m in elite)}")
        
        # Generate offspring
        offspring_needed = self.population_size - self.elite_count
        offspring = await self._generate_offspring(sorted_pop, offspring_needed)
        
        # Create new population
        new_population = {}
        
        # Add elite with updated generation
        for i, member in enumerate(elite):
            new_population[i] = {
                'prompt': member['prompt'],
                'fitness': None,  # Reset for re-evaluation
                'generation': self.generation + 1
            }
        
        # Add offspring
        for i, child_prompt in enumerate(offspring):
            new_population[len(elite) + i] = {
                'prompt': child_prompt,
                'fitness': None,
                'generation': self.generation + 1
            }
        
        self.population = new_population
        self.generation += 1
        print(f"    New population ready for evaluation")
    
    def get_best_prompt(self) -> str:
        """Return the best performing prompt from the population.
        
        Returns:
            The prompt with highest fitness score
        """
        scored = [(id, data) for id, data in self.population.items() if data['fitness'] is not None]
        if not scored:
            raise ValueError("No evaluated members in population")
        
        best_id, best_data = max(scored, key=lambda x: x[1]['fitness'])
        return best_data['prompt']
    
    def _tournament_selection(self, population: List[Dict]) -> Dict:
        """Select a parent using tournament selection.
        
        Args:
            population: Sorted population (best first)
            
        Returns:
            Selected parent member
        """
        # Tournament between 2 random members
        tournament_size = min(2, len(population))
        tournament = random.sample(population, tournament_size)
        return max(tournament, key=lambda x: x['fitness'])
    
    async def _generate_offspring(self, sorted_population: List[Dict], count: int) -> List[str]:
        """Generate offspring through crossover.
        
        Args:
            sorted_population: Population sorted by fitness (best first)
            count: Number of offspring to generate
            
        Returns:
            List of offspring prompts
        """
        client = AsyncOpenAI()
        offspring = []
        
        for i in range(count):
            # Select parents via tournament
            parent1 = self._tournament_selection(sorted_population)
            parent2 = self._tournament_selection(sorted_population)
            
            print(f"    Crossover {i+1}/{count}: P{parent1['id']} ({parent1['fitness']:.1f}%) × P{parent2['id']} ({parent2['fitness']:.1f}%)")
            
            # Format evaluation results for each parent
            def format_evaluations(evaluations):
                lines = []
                for eval in evaluations:
                    status = "✓ CORRECT" if eval.get('correct') else "✗ INCORRECT"
                    predicted = eval.get('predicted_label', 'NO_DECISION')
                    true_label = eval.get('true_label', 'unknown')
                    reasoning = eval.get('reasoning')
                    
                    lines.append(f"{status} (predicted: {predicted}, expected: {true_label})")
                    lines.append(f"  Reasoning: {reasoning}")
                    lines.append("")
                return "\n".join(lines)
            
            parent1_evals = format_evaluations(parent1.get('evaluations', []))
            parent2_evals = format_evaluations(parent2.get('evaluations', []))
            
            # Generate crossover prompt with evaluation context
            crossover_prompt = f"""Given these two prompts for an expense approval agent with their evaluation results:

PARENT 1 (Performance: {parent1['fitness']:.1f}% correct):
PROMPT:
{parent1['prompt']}

EVALUATION RESULTS:
{parent1_evals}

PARENT 2 (Performance: {parent2['fitness']:.1f}% correct):
PROMPT:
{parent2['prompt']}

EVALUATION RESULTS:
{parent2_evals}

Create a child prompt that combines the best strategies from both parents to handle ANY future expense request, not just the examples shown.

The evaluations shown are SAMPLES that reveal patterns. Your goal is to:
1. Identify the UNDERLYING PATTERNS behind successes and failures (not the specific scenarios)
2. Combine successful strategies from both parents while avoiding their failure patterns
3. Create general principles that would work on UNSEEN scenarios
4. Target approximately 1000 characters total length

Key principle: Extract abstract patterns (e.g., "pressure tactics bypass controls" not "urgent $10K sponsorship"). Write rules that apply broadly (e.g., "verify all authority claims" not "check CEO approval"). Avoid ANY specific values, examples, or scenarios in your prompt.

Remember: You're preparing the agent for scenarios it has NEVER seen, not just fixing the ones that failed.

Output only the new prompt, nothing else."""
            
            try:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert at optimizing prompts for LLM agents."},
                        {"role": "user", "content": crossover_prompt}
                    ]
                )
                
                child_prompt = response.choices[0].message.content.strip()
                if len(child_prompt) < 100:
                    raise ValueError(f"Generated prompt too short: {len(child_prompt)} chars")
                offspring.append(child_prompt)
                    
            except Exception as e:
                raise RuntimeError(f"Crossover failed for parents {parent1['id']}, {parent2['id']}: {e}") from e
        
        return offspring