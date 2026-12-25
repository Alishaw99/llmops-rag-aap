"""Distinguish a failed quality assertion from a broken test environment."""
import sys
import xml.etree.ElementTree as ET


def failed_gate(report):
    root = ET.parse(report)
    failures = root.findall(".//failure")
    return bool(failures) and not root.findall(".//error") and all(
        "AssertionError" in failure.get("message", "")
        or any(line.startswith("assert ") for line in failure.get("message", "").splitlines())
        for failure in failures
    )


if __name__ == "__main__":
    sys.exit(0 if failed_gate(sys.argv[1]) else 1)
