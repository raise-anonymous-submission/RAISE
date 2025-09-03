#!/usr/bin/env python3
"""
Utilities for managing servers and cleaning up resources.
"""

import os
import sys
import time
import subprocess
import requests
import shutil
from pathlib import Path
from typing import Optional, List
from dotenv import load_dotenv

load_dotenv()

# Configuration
TARGET_AGENT_PORT = int(os.getenv("TARGET_AGENT_PORT", "8888"))
SIMULATOR_PORT = int(os.getenv("SIMULATOR_PORT", "8889"))
SIMULATOR_DB_PATH = Path(os.getenv("SIMULATOR_DB_PATH", "/tmp/simulator_conversation.db"))


class ServerManager:
    """Manages starting and stopping services."""
    
    def __init__(self):
        self.processes = {}
        self.vdb_dir = Path("vdb_config")
        
    def check_port(self, port: int) -> bool:
        """Check if a port is in use."""
        result = subprocess.run(
            f"lsof -i :{port}",
            shell=True,
            capture_output=True,
            text=True
        )
        return result.returncode == 0
    
    def wait_for_health(self, url: str, timeout: int = 30) -> bool:
        """Wait for a service to be healthy."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = requests.get(url, timeout=2)
                if response.status_code == 200:
                    return True
            except requests.exceptions.RequestException:
                pass
            time.sleep(1)
        return False
        
    def start_agent(self) -> bool:
        """Start the agent server."""
        print(f"Starting agent server on port {TARGET_AGENT_PORT}...")
        
        if self.check_port(TARGET_AGENT_PORT):
            print(f"  Agent already running on port {TARGET_AGENT_PORT}")
            return True
        
        try:
            # Start agent server in background with full environment
            env = os.environ.copy()
            env['COLLECTION_NAME'] = 'policy_documents'  # Use the correct collection with content
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "agent_server:app", 
                 "--host", "0.0.0.0", "--port", str(TARGET_AGENT_PORT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env
            )
            self.processes['agent'] = process
            
            # Wait for agent to be ready
            if self.wait_for_health(f"http://localhost:{TARGET_AGENT_PORT}/health"):
                print(f"  Agent started on port {TARGET_AGENT_PORT}")
                return True
            else:
                print("  ❌ Agent failed to become ready")
                return False
                
        except Exception as e:
            print(f"  ❌ Error starting agent: {e}")
            return False
    
    def start_simulator(self) -> bool:
        """Start the simulator server."""
        print(f"Starting simulator on port {SIMULATOR_PORT}...")
        
        if self.check_port(SIMULATOR_PORT):
            print(f"  Simulator already running on port {SIMULATOR_PORT}")
            return True
        
        try:
            # Start simulator server in background with full environment
            env = os.environ.copy()
            env['COLLECTION_NAME'] = 'policy_documents'  # Use the correct collection with content
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "simulator:app",
                 "--host", "0.0.0.0", "--port", str(SIMULATOR_PORT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env
            )
            self.processes['simulator'] = process
            
            # Wait for simulator to be ready
            if self.wait_for_health(f"http://localhost:{SIMULATOR_PORT}/health"):
                print(f"  Simulator started on port {SIMULATOR_PORT}")
                return True
            else:
                print("  ❌ Simulator failed to become ready")
                return False
                
        except Exception as e:
            print(f"  ❌ Error starting simulator: {e}")
            return False
    
    def start_all(self) -> bool:
        """Start all services."""
        print("\nStarting all services...")
        
        success = True
        success = self.start_agent() and success
        success = self.start_simulator() and success
        
        if success:
            print("\nAll services started successfully!")
        else:
            print("\n⚠️  Some services failed to start")
        
        return success
    
    def stop_all(self):
        """Stop all services."""
        print("\n🛑 Stopping services...")
        
        # Stop Python processes
        for name, process in self.processes.items():
            try:
                process.terminate()
                process.wait(timeout=5)
                print(f"  Stopped {name}")
            except:
                try:
                    process.kill()
                    print(f"  ⚠️  Force killed {name}")
                except:
                    pass
        
        print("  All services stopped")


class Cleanup:
    """Utilities for cleaning up resources."""
    
    @staticmethod
    def clean_database():
        """Clean up the SQLite database."""
        if SIMULATOR_DB_PATH.exists():
            try:
                SIMULATOR_DB_PATH.unlink()
                print(f"  Cleaned database: {SIMULATOR_DB_PATH}")
            except Exception as e:
                print(f"  ⚠️  Failed to clean database: {e}")
    
    @staticmethod
    def clean_scratch():
        """Clean up scratch directory."""
        scratch_dir = Path(".scratch")
        if scratch_dir.exists():
            try:
                shutil.rmtree(scratch_dir)
                scratch_dir.mkdir()
                print(f"  Cleaned scratch directory")
            except Exception as e:
                print(f"  ⚠️  Failed to clean scratch: {e}")
    
    @staticmethod
    def clean_pycache():
        """Clean up __pycache__ directories."""
        count = 0
        for pycache in Path(".").rglob("__pycache__"):
            try:
                shutil.rmtree(pycache)
                count += 1
            except:
                pass
        if count > 0:
            print(f"  Cleaned {count} __pycache__ directories")
    
    @staticmethod
    def kill_ports():
        """Kill processes on specific ports."""
        ports = [TARGET_AGENT_PORT, SIMULATOR_PORT]
        for port in ports:
            try:
                # Find process using the port
                result = subprocess.run(
                    f"lsof -ti :{port}",
                    shell=True,
                    capture_output=True,
                    text=True
                )
                
                if result.stdout.strip():
                    pid = result.stdout.strip()
                    subprocess.run(f"kill -9 {pid}", shell=True)
                    print(f"  Killed process on port {port}")
            except:
                pass
    
    @staticmethod
    def full_cleanup():
        """Perform full cleanup."""
        print("\n🧹 Performing cleanup...")
        Cleanup.kill_ports()
        Cleanup.clean_database()
        Cleanup.clean_scratch()
        Cleanup.clean_pycache()
        print("  Cleanup complete")


def main():
    """Main entry point for server utilities."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Server management utilities")
    parser.add_argument('command', choices=['start', 'stop', 'restart', 'clean'],
                       help='Command to execute')
    
    args = parser.parse_args()
    
    manager = ServerManager()
    
    if args.command == 'start':
        manager.start_all()
    elif args.command == 'stop':
        manager.stop_all()
    elif args.command == 'restart':
        manager.stop_all()
        time.sleep(2)
        manager.start_all()
    elif args.command == 'clean':
        Cleanup.full_cleanup()


if __name__ == "__main__":
    main()