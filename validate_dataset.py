"""Entry point required by the case study: python validate_dataset.py [dataset.yaml]"""

import sys

from dataset_qa.cli import main

if __name__ == "__main__":
    sys.exit(main())
