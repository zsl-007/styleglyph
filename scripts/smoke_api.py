"""Run the API integration smoke suite, including marked-output/audit pairing.

Run from the repository root with base requirements installed:
    python -m scripts.smoke_api
"""
import sys
import unittest

from tests.test_api import ApiIntegrationTests


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ApiIntegrationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
