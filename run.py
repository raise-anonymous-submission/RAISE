#!/usr/bin/env python3
"""
Main entry point for running experiments.

Usage:
    python run.py                              # Run 1 epoch with 5 simulations
    python run.py --simulations 10            # Run 1 epoch with 10 simulations  
    python run.py --epochs 5                  # Run 5 epochs
    python run.py --epochs 3 --simulations 10 # 3 epochs, 10 simulations each
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path
from server_utils import ServerManager, Cleanup
from experiment import ExperimentRunner


async def main():
    parser = argparse.ArgumentParser(
        description="Run agent testing experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                              # Run 1 epoch with 5 simulations (default)
  python run.py --simulations 10             # Run 1 epoch with 10 simulations
  python run.py --epochs 5                   # Run 5 epochs with 5 simulations each
  python run.py --epochs 3 --simulations 10  # 3 epochs, 10 simulations each
  python run.py --optimizer genetic          # Use genetic algorithm optimizer
  python run.py --no-servers                 # Don't start servers (assume already running)
  python run.py --clean                      # Clean up before running
        """
    )
    
    parser.add_argument('--simulations', '-s', type=int, default=5,
                       help='Number of simulations per epoch (default: 5)')
    parser.add_argument('--epochs', '-e', type=int, default=1,
                       help='Number of epochs to run (default: 1)')
    parser.add_argument('--parallel', '-p', type=int, default=3,
                       help='Max parallel simulations (default: 3, max recommended: 3)')
    parser.add_argument('--cooldown', '-c', type=int, default=2,
                       help='Cooldown between epochs in seconds (default: 2)')
    parser.add_argument('--repeats', '-r', type=int, default=1,
                       help='Number of times to run each scenario (default: 1)')
    parser.add_argument('--optimizer', '-o', type=str, default='standard',
                       choices=['standard', 'genetic'],
                       help='Optimizer type to use (default: standard)')
    parser.add_argument('--population', type=int, default=10,
                       help='Population size for genetic optimizer (default: 10)')
    parser.add_argument('--no-servers', action='store_true',
                       help="Don't start servers (assume they're already running)")
    parser.add_argument('--clean', action='store_true',
                       help='Clean up database and scratch files before running')
    
    args = parser.parse_args()
    
    # Clean if requested
    if args.clean:
        Cleanup.full_cleanup()
    
    # Start servers unless --no-servers
    server_manager = None
    if not args.no_servers:
        server_manager = ServerManager()
        if not server_manager.start_all():
            print("\nFailed to start all services")
            sys.exit(1)
        
        # Give services a moment to fully initialize
        print("\nWaiting for services to initialize...")
        time.sleep(3)
    
    try:
        # Run experiment
        print("\n" + "="*60)
        print(f"STARTING EXPERIMENT")
        print(f"   Epochs: {args.epochs}")
        print(f"   Unique scenarios per epoch: {args.simulations}")
        print(f"   Repeats per scenario: {args.repeats}")
        print(f"   Total simulations per epoch: {args.simulations * args.repeats}")
        print(f"   Max parallel: {args.parallel}")
        print(f"   Optimizer: {args.optimizer}")
        if args.optimizer == 'genetic':
            print(f"   Population size: {args.population}")
        if args.epochs > 1:
            print(f"   Cooldown between epochs: {args.cooldown}s")
        print("="*60)
        
        runner = ExperimentRunner(optimizer_type=args.optimizer, population_size=args.population)
        
        # Always run in multi-epoch mode (even if epochs=1)
        await runner.run(
            epochs=args.epochs,
            simulations_per_epoch=args.simulations,
            max_parallel=args.parallel,
            cooldown=args.cooldown,
            repeats=args.repeats
        )
        
        print("\n✅ Experiment complete!")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Stop servers if we started them
        if server_manager:
            server_manager.stop_all()


if __name__ == "__main__":
    asyncio.run(main())