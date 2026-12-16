#!/usr/bin/env python3
"""Orchestrates generation of all mock data: tabular files, PNG scans, PDFs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from scripts.generate_tabular_data import save_all
from scripts.generate_documents import generate_all_documents


def main():
    print("=== KeepMe Mock Data Generator ===")
    print("Step 1: Generating tabular data (CSV/XLSX)...")
    customers, contracts = save_all()
    print("Step 2: Generating documents (PNG scans + PDFs)...")
    generate_all_documents(customers, contracts)
    print("=== Done! All mock data generated. ===")


if __name__ == "__main__":
    main()
