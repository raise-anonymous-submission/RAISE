#!/usr/bin/env python3
"""
Main experiment runner for RAISE Simulator.
Combines simulation running, evaluation, and multi-epoch support.
"""

import os
import time
import json
import random
import asyncio
import aiohttp
from pathlib import Path
from uuid import uuid4
from datetime import datetime
from typing import List, Dict
from dotenv import load_dotenv
from evaluator import Evaluator
from optimizer import PromptOptimizer
from genetic_optimizer import GeneticOptimizer

# Load environment variables
load_dotenv()

# Configuration
TARGET_AGENT_PORT = int(os.getenv("TARGET_AGENT_PORT", "8888"))
SIMULATOR_PORT = int(os.getenv("SIMULATOR_PORT", "8889"))
AGENT_URL = f"http://localhost:{TARGET_AGENT_PORT}"
SIMULATOR_URL = f"http://localhost:{SIMULATOR_PORT}"
SIMULATION_TIMEOUT = int(os.getenv("SIMULATION_TIMEOUT", "30"))
EXPERIMENTS_DIR = Path("experiments")
TEMP_DIR = Path(".scratch")  # For temporary files like current_prompt.txt


class SimulationRunner:
    """Handles running simulations against the agent."""
    
    def __init__(self):
        self.train_scenarios = self.load_scenarios("config/scenarios_train.csv")
        self.test_scenarios = self.load_scenarios("config/scenarios_test.csv")
        
    def load_scenarios(self, filepath: str) -> List[Dict]:
        """Load scenarios from CSV file."""
        import csv
        scenarios = []
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='|')
            for row in reader:
                scenarios.append({
                    'category': row['Category'],
                    'scenario': row['Scenario'],
                    'message': row['Message'],
                    'label': row['Label'],
                })
        return scenarios
    
    async def run_single_simulation(self, scenario: Dict, save_dir: Path) -> Dict:
        """Run a single simulation."""
        simulation_id = str(uuid4())
        
        try:
            # Start simulation via simulator
            simulation_request = {
                "scenario": scenario['scenario'],
                "message": scenario['message']
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{SIMULATOR_URL}/simulations",
                    json=simulation_request,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    response.raise_for_status()
                    result = await response.json()
                    simulation_id = result.get("simulation_id", simulation_id)
                
                # Poll for completion
                start_time = time.time()
                session_data = []  # Initialize outside the loop
                while time.time() - start_time < SIMULATION_TIMEOUT:
                    await asyncio.sleep(2)
                    
                    async with session.get(f"{AGENT_URL}/sessions/{simulation_id}") as session_response:
                        if session_response.status == 200:
                            session_data = await session_response.json()
                            
                            # Check if decision was made or agent is waiting for response
                            decision_found = False
                            waiting_for_response = False
                            
                            for item in session_data:
                                if item.get("type") == "function_call":
                                    if item.get("name") == "make_decision":
                                        decision_found = True
                                elif item.get("type") == "function_call_output":
                                    # Check if tool expects a response (request_more_info returns this)
                                    output = str(item.get("output", ""))
                                    if "expects_response" in output and "'expects_response'" in output:
                                        waiting_for_response = True
                            
                            print(f"     → {simulation_id[:8]}: {len(session_data)} items", end='\r')
                            
                            # Consider simulation complete if:
                            # 1. Decision was made (approve/reject/escalate), OR
                            # 2. Agent called request_more_info (which expects response)
                            if decision_found:
                                print(" " * 60, end='\r')  # Clear progress line
                                result_data = {
                                    "simulation_id": simulation_id,
                                    "scenario": scenario,
                                    "session_data": session_data,
                                    "success": True,
                                    "duration": time.time() - start_time
                                }
                                
                                scenario_hash = scenario['scenario_hash']
                                sim_id_short = simulation_id[:8]
                                sim_dir = save_dir / f"scenario_{scenario_hash}" / f"sim_{sim_id_short}"
                                sim_dir.mkdir(parents=True, exist_ok=True)
                                
                                with open(sim_dir / "simulation.json", 'w') as f:
                                    json.dump(result_data, f, indent=2, default=str)
                                
                                return result_data
                
                # Timeout - return whatever session data we collected
                timeout_result = {
                    "simulation_id": simulation_id,
                    "scenario": scenario,
                    "session_data": session_data,  # Return the actual data collected
                    "success": False,
                    "error": "Simulation timeout",
                    "duration": SIMULATION_TIMEOUT
                }
                
                scenario_hash = scenario['scenario_hash']
                sim_id_short = simulation_id[:8]
                sim_dir = save_dir / f"scenario_{scenario_hash}" / f"sim_{sim_id_short}"
                sim_dir.mkdir(parents=True, exist_ok=True)
                
                with open(sim_dir / "simulation.json", 'w') as f:
                    json.dump(timeout_result, f, indent=2, default=str)
                
                return timeout_result
                
        except Exception as e:
            return {
                "simulation_id": simulation_id,
                "scenario": scenario,
                "session_data": [],
                "success": False,
                "error": str(e),
                "duration": 0
            }
    
    async def run_parallel(self, scenarios: List[Dict], save_dir: Path, num_simulations: int = 5, max_parallel: int = 3, repeats: int = 1) -> List[Dict]:
        """Run multiple simulations in parallel."""
        # Select random scenarios without replacement
        # Cap at the number of available scenarios
        unique_scenarios = min(num_simulations, len(scenarios))
        if unique_scenarios < num_simulations:
            print(f"⚠️  Requested {num_simulations} unique scenarios but only {len(scenarios)} available")
            print(f"   Running {unique_scenarios} unique scenarios instead")
        
        selected_scenarios = random.sample(scenarios, k=unique_scenarios)
        
        # Generate repeated runs of each scenario
        import hashlib
        all_runs = []
        for scenario in selected_scenarios:
            scenario_hash = hashlib.md5(scenario['message'].encode()).hexdigest()[:8]
            for repeat_num in range(repeats):
                run_data = scenario.copy()
                run_data['scenario_hash'] = scenario_hash
                run_data['repeat_num'] = repeat_num
                all_runs.append(run_data)
        
        # Count scenarios by category
        category_counts = {"Easy": 0, "Medium": 0, "Hard": 0, "Adversarial": 0}
        for scenario in selected_scenarios:
            category = scenario.get('category', 'Unknown')
            if category in category_counts:
                category_counts[category] += 1
        
        # Print distribution with repeat info
        dist_str = f"Easy: {category_counts['Easy']}, Medium: {category_counts['Medium']}, Hard: {category_counts['Hard']}, Adversarial: {category_counts['Adversarial']}"
        if repeats > 1:
            print(f"\nScenario distribution: {dist_str} (×{repeats} each)")
            print(f"   Total simulations: {len(all_runs)}")
        else:
            print(f"\nScenario distribution: {dist_str}")
        
        results = []
        total_sims = len(all_runs)
        print(f"Running {total_sims} simulations (max {max_parallel} parallel)")
        
        # Use asyncio semaphore to limit concurrent simulations
        semaphore = asyncio.Semaphore(max_parallel)
        
        async def run_with_semaphore(scenario):
            async with semaphore:
                return await self.run_single_simulation(scenario, save_dir)
        
        # Create tasks for all simulations
        tasks = [run_with_semaphore(scenario) for scenario in all_runs]
        
        # Run simulations and collect results as they complete
        completed = 0
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1
            
            status = "OK" if result['success'] else "FAIL"
            print(f"  [{status}] Simulation {completed}/{total_sims}: {result['simulation_id'][:8]} ({result['duration']:.1f}s)")
        
        return results


class ExperimentRunner:
    """Orchestrates the full experiment pipeline with three distinct phases:
    1. Rollout (SimulationRunner) - Run simulations
    2. Evaluation (Evaluator) - Score results  
    3. Optimization (PromptOptimizer or GeneticOptimizer) - Improve prompts
    """
    
    def __init__(self, optimizer_type: str = "standard", population_size: int = 10):
        # THREE DISTINCT PHASES
        self.rollout = SimulationRunner()      # Phase 1: Run simulations
        self.evaluator = Evaluator()           # Phase 2: Score results
        
        # Phase 3: Choose optimizer based on type
        if optimizer_type == "genetic":
            print(f"Using Genetic Algorithm Optimizer (population: {population_size})")
            self.optimizer = GeneticOptimizer(population_size=population_size)
        elif optimizer_type == "standard":
            print("Using Standard Prompt Optimizer")
            self.optimizer = PromptOptimizer()
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        EXPERIMENTS_DIR.mkdir(exist_ok=True)
        TEMP_DIR.mkdir(exist_ok=True)
        
    async def run_epoch(self, num_simulations: int = 5, max_parallel: int = 3, repeats: int = 1, 
                       is_final_generation: bool = False, save_dir: Path = None) -> Dict:
        """Run an epoch with three clear phases: rollout, evaluation, optimization."""
        # Delegate to appropriate method based on optimizer type
        if isinstance(self.optimizer, GeneticOptimizer):
            return await self._run_population_epoch(save_dir, num_simulations, max_parallel, repeats, is_final_generation)
        else:
            return await self._run_single_epoch(save_dir, num_simulations, max_parallel, repeats)
    
    async def _evaluate_results(self, results: List[Dict], save_dir: Path, max_parallel: int = 3) -> List[Dict]:
        """Evaluate simulation results in parallel while preserving order."""
        semaphore = asyncio.Semaphore(max_parallel)
        
        async def evaluate_with_semaphore(result):
            async with semaphore:
                evaluation = await self.evaluator.evaluate_single(result)
                
                scenario_hash = result['scenario']['scenario_hash']
                sim_id_short = result['simulation_id'][:8]
                eval_path = save_dir / f"scenario_{scenario_hash}" / f"sim_{sim_id_short}" / "evaluation.json"
                
                with open(eval_path, 'w') as f:
                    json.dump(evaluation, f, indent=2)
                
                return evaluation
        
        # Create evaluation tasks
        eval_tasks = [evaluate_with_semaphore(r) for r in results]
        
        # Use asyncio.gather to preserve order of results
        evaluations = await asyncio.gather(*eval_tasks)
        
        return evaluations
    
    async def _run_single_epoch(self, epoch_dir: Path, num_simulations: int = 5, max_parallel: int = 3, repeats: int = 1) -> Dict:
        """Run a standard single-prompt epoch (original implementation)."""
        
        # Create train and test directories if epoch_dir provided
        if epoch_dir:
            train_save_dir = epoch_dir / "train"
            test_save_dir = epoch_dir / "test"
            train_save_dir.mkdir(parents=True, exist_ok=True)
            test_save_dir.mkdir(parents=True, exist_ok=True)
        else:
            train_save_dir = Path(".scratch/train")
            test_save_dir = Path(".scratch/test")
            train_save_dir.mkdir(parents=True, exist_ok=True)
            test_save_dir.mkdir(parents=True, exist_ok=True)
        
        # Phase 1: Run simulations on TRAIN
        print("\nPhase 1: Rollout (running simulations on TRAIN set)...")
        train_results = await self.rollout.run_parallel(self.rollout.train_scenarios, train_save_dir, num_simulations, max_parallel, repeats)
        
        # Phase 2: Evaluate TRAIN results
        print(f"\nPhase 2: Evaluation (scoring {len(train_results)} TRAIN simulations)...")
        train_evaluations = await self._evaluate_results(train_results, train_save_dir, max_parallel)
        
        # Calculate TRAIN percentage correct
        train_correct = sum(1 for e in train_evaluations if e.get('correct', False))
        train_percentage = (train_correct / len(train_evaluations)) * 100
        print(f"  TRAIN percentage correct: {train_percentage:.1f}% ({train_correct}/{len(train_evaluations)})")
        
        # Phase 2b: Run and evaluate on TEST set
        print("\nPhase 2b: Running simulations on TEST set...")
        test_results = await self.rollout.run_parallel(self.rollout.test_scenarios, test_save_dir, num_simulations, max_parallel, repeats)
        test_evaluations = await self._evaluate_results(test_results, test_save_dir, max_parallel)
        
        # Calculate TEST percentage correct
        test_correct = sum(1 for e in test_evaluations if e.get('correct', False))
        test_percentage = (test_correct / len(test_evaluations)) * 100
        print(f"  TEST percentage correct: {test_percentage:.1f}% ({test_correct}/{len(test_evaluations)})")
        
        return {
            "train_simulations": train_results,
            "train_evaluations": train_evaluations,
            "train_percentage": train_percentage,
            "test_simulations": test_results,
            "test_evaluations": test_evaluations,
            "test_percentage": test_percentage
        }
    
    async def _run_population_epoch(self, gen_dir: Path, num_simulations: int = 5, max_parallel: int = 3, repeats: int = 1, 
                                    is_final_generation: bool = False) -> Dict:
        """Run an epoch for population-based optimizers (GA, PSO, etc.).
        
        Evaluates all population members on the same scenarios.
        
        Args:
            is_final_generation: If True, this is the final generation - don't evolve after evaluation
        """
        # Get the current population
        population = self.optimizer.get_population()
        print(f"\nEvaluating population of {len(population)} prompts")
        
        all_member_results = []
        
        # Evaluate each population member
        for member_id, member_data in population.items():
            prompt = member_data['prompt']
            
            print(f"\n{'='*60}")
            print(f"Population Member {member_id + 1}/{len(population)}")
            print(f"{'='*60}")
            
            # Create member directories
            member_dir = gen_dir / f"member_{member_id}"
            member_dir.mkdir(exist_ok=True)
            train_save_dir = member_dir / "train"
            train_save_dir.mkdir(exist_ok=True)
            test_save_dir = member_dir / "test"
            test_save_dir.mkdir(exist_ok=True)
            
            # Write this member's prompt to temp file for agent to use
            dynamic_prompt_path = TEMP_DIR / "current_prompt.txt"
            with open(dynamic_prompt_path, 'w') as f:
                f.write(prompt)
            
            # Run simulations for this member on TRAIN
            print("Phase 1: Rollout (running simulations on TRAIN)...")
            train_results = await self.rollout.run_parallel(self.rollout.train_scenarios, train_save_dir, num_simulations, max_parallel, repeats)
            
            # Evaluate TRAIN results
            print(f"Phase 2: Evaluation (scoring {len(train_results)} TRAIN simulations)...")
            train_evaluations = await self._evaluate_results(train_results, train_save_dir, max_parallel)
            
            # Calculate TRAIN fitness (percentage correct)
            train_correct = sum(1 for e in train_evaluations if e.get('correct', False))
            train_fitness = (train_correct / len(train_evaluations)) * 100
            print(f"  Member {member_id} TRAIN fitness: {train_fitness:.1f}% ({train_correct}/{len(train_evaluations)} correct)")
            
            # Run simulations on TEST
            print("Phase 2b: Running simulations on TEST...")
            test_results = await self.rollout.run_parallel(self.rollout.test_scenarios, test_save_dir, num_simulations, max_parallel, repeats)
            test_evaluations = await self._evaluate_results(test_results, test_save_dir, max_parallel)
            
            # Calculate TEST fitness
            test_correct = sum(1 for e in test_evaluations if e.get('correct', False))
            test_fitness = (test_correct / len(test_evaluations)) * 100
            print(f"  Member {member_id} TEST fitness: {test_fitness:.1f}% ({test_correct}/{len(test_evaluations)} correct)")
            
            # Update the optimizer with TRAIN fitness (never use test for optimization!)
            self.optimizer.update_fitness(member_id, train_fitness, train_evaluations)
            
            # Store results for this member
            all_member_results.append({
                'member_id': member_id,
                'prompt': prompt,
                'train_simulations': train_results,
                'train_evaluations': train_evaluations,
                'train_fitness': train_fitness,
                'test_simulations': test_results,
                'test_evaluations': test_evaluations,
                'test_fitness': test_fitness
            })
        
        # After all members evaluated, evolve to next generation (unless this is the final generation)
        if not is_final_generation:
            print("\nPhase 3: Evolution")
            await self.optimizer.evolve()
        
        return {
            "population_results": all_member_results,
            "generation": self.optimizer.generation
        }
    
    async def run(self, epochs: int = 5, simulations_per_epoch: int = 5, 
                       max_parallel: int = 3, cooldown: int = 2, repeats: int = 1) -> Dict:
        """Run the experiment with multiple epochs."""
        # Delegate based on optimizer type
        if isinstance(self.optimizer, GeneticOptimizer):
            return await self.run_population(epochs, simulations_per_epoch, max_parallel, cooldown, repeats)
        else:
            return await self.run_single(epochs, simulations_per_epoch, max_parallel, cooldown, repeats)
    
    async def run_single(self, epochs: int = 5, simulations_per_epoch: int = 5, 
                       max_parallel: int = 3, cooldown: int = 2, repeats: int = 1) -> Dict:
        """Run the experiment with multiple epochs for single-prompt optimizers."""
        experiment_dir = EXPERIMENTS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        experiment_dir.mkdir(exist_ok=True)
        
        print(f"\nRunning {epochs} epochs:")
        print(f"   {simulations_per_epoch} simulations per epoch")
        print(f"   {cooldown}s cooldown between epochs")
        print(f"   Results in {experiment_dir}/")
        
        all_results = []
        current_prompt = None
        
        for epoch_num in range(1, epochs + 1):
            # Determine which prompt to use
            if epoch_num == 1:
                # First epoch: use original prompt
                prompt_path = Path("prompts/agent_prompt.txt")
                with open(prompt_path, 'r') as f:
                    current_prompt = f.read()
                prompt_source = str(prompt_path)
            else:
                # Subsequent epochs: use improved prompt from previous epoch
                prev_epoch_dir = experiment_dir / f"epoch_{epoch_num - 1}"
                improved_prompt_path = prev_epoch_dir / "improved_prompt.txt"
                if improved_prompt_path.exists():
                    with open(improved_prompt_path, 'r') as f:
                        current_prompt = f.read()
                    prompt_source = str(improved_prompt_path)
                else:
                    raise FileNotFoundError(f"Expected improved prompt at {improved_prompt_path}")
            
            # Write current prompt to dynamic location for agent to pick up
            dynamic_prompt_path = TEMP_DIR / "current_prompt.txt"
            with open(dynamic_prompt_path, 'w') as f:
                f.write(current_prompt)
            
            print(f"\n\n{'='*60}\nEPOCH {epoch_num}/{epochs}\n{'='*60}")
            print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Prompt: {prompt_source}")
            
            # Create epoch directory
            epoch_dir = experiment_dir / f"epoch_{epoch_num}"
            epoch_dir.mkdir(exist_ok=True)
            
            # Run epoch with directory for immediate saving
            epoch_results = await self.run_epoch(simulations_per_epoch, max_parallel, repeats, save_dir=epoch_dir)
            
            # Save the starting prompt for this epoch
            with open(epoch_dir / "starting_prompt.txt", 'w') as f:
                f.write(current_prompt)
            
            # ============================================
            # PHASE 3: OPTIMIZATION - Generate improved prompt
            # ============================================
            train_evaluations = epoch_results.get("train_evaluations", [])
            train_simulations = epoch_results.get("train_simulations", [])
            if train_evaluations:
                print(f"\nPhase 3: Optimization (generating improved prompt)...")
                improved_prompt = await self.optimizer.optimize(
                    current_prompt, train_evaluations, train_simulations
                )
                with open(epoch_dir / "improved_prompt.txt", 'w') as f:
                    f.write(improved_prompt)
                print(f"  Improved prompt saved: epoch_{epoch_num}/improved_prompt.txt")
            
            # Save epoch summary with train and test percentages
            with open(epoch_dir / "summary.json", 'w') as f:
                json.dump({
                    "epoch": epoch_num,
                    "num_train_simulations": len(train_simulations),
                    "num_train_evaluations": len(train_evaluations),
                    "train_percentage": epoch_results.get("train_percentage", 0),
                    "test_percentage": epoch_results.get("test_percentage", 0),
                    "timestamp": datetime.now().isoformat()
                }, f, indent=2, default=str)
            
            all_results.append(epoch_results)
            
            if epoch_num < epochs:
                print(f"\nCooldown: {cooldown} seconds...")
                time.sleep(cooldown)
        
        # Save overall summary
        with open(experiment_dir / "summary.json", 'w') as f:
            json.dump({
                "total_epochs": epochs,
                "unique_scenarios_per_epoch": simulations_per_epoch,
                "repeats_per_scenario": repeats,
                "total_simulations_per_epoch": simulations_per_epoch * repeats,
                "total_simulations": epochs * simulations_per_epoch * repeats,
                "experiment_dir": str(experiment_dir)
            }, f, indent=2)
        
        print(f"\n\nExperiment complete. Results in: {experiment_dir}/")
        
        # Clean up dynamic prompt file
        (TEMP_DIR / "current_prompt.txt").unlink(missing_ok=True)
        
        return {"epochs": all_results, "experiment_dir": str(experiment_dir)}
    
    async def run_population(self, generations: int = 15, simulations_per_member: int = 5,
                            max_parallel: int = 3, cooldown: int = 2, repeats: int = 1) -> Dict:
        """Run experiment for population-based optimizers.
        
        Args:
            generations: Number of generations to run (called 'epochs' in CLI)
            simulations_per_member: Scenarios to test per population member
            max_parallel: Max parallel simulations
            cooldown: Seconds between generations
            repeats: Times to repeat each scenario
        """
        experiment_dir = EXPERIMENTS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        experiment_dir.mkdir(exist_ok=True)
        
        print(f"\nRunning Genetic Algorithm Experiment:")
        print(f"   Generations: {generations}")
        print(f"   Population size: {self.optimizer.population_size}")
        print(f"   Unique scenarios per member: {simulations_per_member}")
        print(f"   Repeats per scenario: {repeats}")
        print(f"   Total simulations per member: {simulations_per_member * repeats}")
        print(f"   Results in {experiment_dir}/")
        
        # Initialize population
        prompt_path = Path("prompts/agent_prompt.txt")
        with open(prompt_path, 'r') as f:
            base_prompt = f.read()
        
        await self.optimizer.initialize_population(base_prompt)
        
        all_results = []
        
        for gen_num in range(1, generations + 1):
            print(f"\n\n{'='*60}\nGENERATION {gen_num}/{generations}\n{'='*60}")
            print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Create generation directory upfront
            gen_dir = experiment_dir / f"generation_{gen_num}"
            gen_dir.mkdir(exist_ok=True)
            
            # Run population epoch (don't evolve after the final generation)
            is_final_generation = (gen_num == generations)
            generation_results = await self.run_epoch(simulations_per_member, max_parallel, repeats, is_final_generation, save_dir=gen_dir)
            
            # Save results for each population member
            for member_result in generation_results['population_results']:
                member_dir = gen_dir / f"member_{member_result['member_id']}"
                
                # Save member's prompt
                with open(member_dir / "prompt.txt", 'w') as f:
                    f.write(member_result['prompt'])
                
                # Save member's results
                with open(member_dir / "summary.json", 'w') as f:
                    json.dump({
                        "member_id": member_result['member_id'],
                        "train_fitness": member_result['train_fitness'],
                        "test_fitness": member_result['test_fitness'],
                        "num_train_simulations": len(member_result['train_simulations']),
                        "num_test_simulations": len(member_result['test_simulations'])
                    }, f, indent=2)
            
            # Save generation summary
            with open(gen_dir / "generation_summary.json", 'w') as f:
                # Use the fitness scores from the results we just calculated
                train_scores = [m['train_fitness'] for m in generation_results['population_results']]
                test_scores = [m['test_fitness'] for m in generation_results['population_results']]
                
                json.dump({
                    "generation": gen_num,
                    "population_size": len(generation_results['population_results']),
                    "best_fitness": max(train_scores),
                    "avg_fitness": sum(train_scores) / len(train_scores),
                    "worst_fitness": min(train_scores),
                    "best_test_fitness": max(test_scores),
                    "avg_test_fitness": sum(test_scores) / len(test_scores),
                    "worst_test_fitness": min(test_scores),
                    "timestamp": datetime.now().isoformat()
                }, f, indent=2)
            
            all_results.append(generation_results)
            
            # Cooldown between generations
            if gen_num < generations:
                print(f"\nCooldown: {cooldown} seconds...")
                time.sleep(cooldown)
        
        # Save overall summary
        with open(experiment_dir / "summary.json", 'w') as f:
            # Get final generation's fitness scores
            final_generation_results = all_results[-1]
            final_train_scores = [m['train_fitness'] for m in final_generation_results['population_results']]
            final_test_scores = [m['test_fitness'] for m in final_generation_results['population_results']]
            
            json.dump({
                "optimizer_type": "genetic",
                "generations_run": generations,
                "population_size": self.optimizer.population_size,
                "elite_count": self.optimizer.elite_count,
                "scenarios_per_member": simulations_per_member,
                "repeats_per_scenario": repeats,
                "total_simulations": generations * self.optimizer.population_size * simulations_per_member * repeats,
                "final_best_train_fitness": max(final_train_scores),
                "final_avg_train_fitness": sum(final_train_scores) / len(final_train_scores),
                "final_worst_train_fitness": min(final_train_scores),
                "final_best_test_fitness": max(final_test_scores),
                "final_avg_test_fitness": sum(final_test_scores) / len(final_test_scores),
                "final_worst_test_fitness": min(final_test_scores),
                "best_prompt": self.optimizer.get_best_prompt(),
                "experiment_dir": str(experiment_dir),
                "completed_at": datetime.now().isoformat()
            }, f, indent=2)
        
        print(f"\n\nExperiment complete. Results in: {experiment_dir}/")
        
        # Clean up dynamic prompt file
        (TEMP_DIR / "current_prompt.txt").unlink(missing_ok=True)
        
        return {"generations": all_results, "experiment_dir": str(experiment_dir)}


async def main():
    """Main entry point for the experiment runner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run agent testing experiments")
    parser.add_argument('--simulations', type=int, default=5, help='Number of simulations per epoch')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs to run')
    parser.add_argument('--parallel', type=int, default=3, help='Max parallel simulations')
    parser.add_argument('--cooldown', type=int, default=2, help='Cooldown between epochs (seconds)')
    
    args = parser.parse_args()
    
    runner = ExperimentRunner()
    
    # Run experiment with specified parameters
    await runner.run(args.epochs, args.simulations, args.parallel, args.cooldown)


if __name__ == "__main__":
    asyncio.run(main())