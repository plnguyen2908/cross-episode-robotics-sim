"""Preferred CLI for generating the fine-tuning and evaluation sets.

The training_dataset entry point and stored train split remain compatible.
"""
from .training_dataset import main

if __name__ == '__main__':
    raise SystemExit(main())
