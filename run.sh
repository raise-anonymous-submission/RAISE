#!/bin/bash
# Run experiment(s) with the simplified experiment runner
# Usage: ./run.sh [simulations] [epochs] [parallel] [repeats] [optimizer] [population] [--no-servers]
#   simulations: Number of unique scenarios per epoch (default: 5)
#   epochs: Number of epochs/generations (default: 1)
#   parallel: Max parallel simulations (default: 3, max recommended: 3)
#   repeats: Number of times to run each scenario (default: 1)
#   optimizer: Optimizer type - standard or genetic (default: genetic)
#   population: Population size for genetic optimizer (default: 10)
#   --no-servers: Don't start servers (assume they're already running)
#
# Examples:
#   ./run.sh                # 5 scenarios, genetic optimizer, pop 10
#   ./run.sh 10             # 10 scenarios, genetic optimizer, pop 10
#   ./run.sh 10 5           # 10 scenarios, 5 generations, pop 10
#   ./run.sh 10 5 3         # 10 scenarios, 5 generations, max 3 parallel
#   ./run.sh 10 5 3 1 genetic 20  # Genetic with population of 20
#   ./run.sh 10 5 3 1 standard    # Standard optimizer (pop ignored)
#   ./run.sh 2 3 10 1 genetic 5 --no-servers  # Pop of 5, no servers

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Error: Virtual environment not found at .venv"
    echo "   Please run 'uv sync' to create and install dependencies"
    exit 1
fi

# Load environment variables from .env file if it exists
if [ -f ".env" ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Activate virtual environment
source .venv/bin/activate
if [ $? -ne 0 ]; then
    echo "❌ Error: Failed to activate virtual environment"
    exit 1
fi

# Parse arguments
SIMULATIONS=${1:-2}
EPOCHS=${2:-2}  # Default to 2 generations for testing
PARALLEL=${3:-10}
REPEATS=${4:-1}
OPTIMIZER=${5:-genetic}  # Default to genetic optimizer
POPULATION=${6:-10}  # Default population size of 10

# Check for --no-servers flag
NO_SERVERS=""
if [[ "$*" == *"--no-servers"* ]]; then
    NO_SERVERS="--no-servers"
    echo "ℹ️  Skipping server startup (assuming they're already running)"
fi

# Show which optimizer is being used
if [ "$OPTIMIZER" == "genetic" ]; then
    echo "🧬 Using Genetic Algorithm optimizer (population size: $POPULATION)"
    echo "   Running up to $EPOCHS generations..."
else
    echo "📝 Using Standard single-prompt optimizer"
    echo "   Running $EPOCHS epochs..."
fi

# Run the experiment
python run.py --simulations $SIMULATIONS --epochs $EPOCHS --parallel $PARALLEL --repeats $REPEATS --optimizer $OPTIMIZER --population $POPULATION $NO_SERVERS
