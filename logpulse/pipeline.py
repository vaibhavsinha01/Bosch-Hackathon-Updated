"""Compatibility entry point: `python -m logpulse.pipeline [--from STAGE] [--to STAGE]`.
The stage order and logic live in logpulse/orchestrator.py."""
from logpulse.orchestrator import main

if __name__ == "__main__":
    main()
