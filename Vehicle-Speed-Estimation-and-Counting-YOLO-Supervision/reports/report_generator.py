"""
report_generator.py
--------------------
Single consolidated overspeed report, with each vehicle shown as its own
nicely formatted, detailed card (combining the per-vehicle detail style
with the single-file convenience).

Usage (matches main.py, no changes needed there):
    from reports.report_generator import generate_report
    report_path = generate_report(tracker_id, class_name, speed)
"""

import os
from datetime import datetime

from config import SPEED_LIMIT

OUTPUT_DIR = "reports/generated_reports"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "overspeed_report.txt")

WIDTH = 50

# Keeps all violations recorded during this run, in order.
_violations = []


def generate_report(tracker_id, class_name, speed, speed_limit: float = SPEED_LIMIT) -> str:
    """
    Records a new overspeed violation and rewrites the single consolidated
    report file, with every violation shown as its own detailed card.
    Returns the report path.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    excess = speed - speed_limit
    severity = _classify_severity(excess)
    timestamp = datetime.now()

    _violations.append({
        "tracker_id": tracker_id,
        "class_name": class_name,
        "speed": speed,
        "speed_limit": speed_limit,
        "excess": excess,
        "severity": severity,
        "timestamp": timestamp,
    })

    report_text = _build_report_text(_violations)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    return OUTPUT_FILE


def _classify_severity(excess: float) -> str:
    if excess < 10:
        return "Minor"
    elif excess < 30:
        return "Moderate"
    else:
        return "Severe"


def _build_summary_header(violations: list) -> list:
    border = "=" * WIDTH
    now = datetime.now()

    return [
        border,
        "OVERSPEED VIOLATION REPORT".center(WIDTH),
        border,
        "",
        f"{'Report Generated':<20}: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"{'Total Violations':<20}: {len(violations)}",
        "",
    ]


def _build_violation_card(index: int, v: dict) -> list:
    divider = "-" * WIDTH

    return [
        divider,
        f" VIOLATION #{index}".ljust(WIDTH),
        divider,
        f"{'Date':<16}: {v['timestamp'].strftime('%Y-%m-%d')}",
        f"{'Time':<16}: {v['timestamp'].strftime('%H:%M:%S')}",
        "",
        f"{'Vehicle ID':<16}: #{v['tracker_id']}",
        f"{'Vehicle Type':<16}: {v['class_name']}",
        "",
        f"{'Recorded Speed':<16}: {v['speed']:.1f} km/h",
        f"{'Speed Limit':<16}: {v['speed_limit']:.1f} km/h",
        f"{'Excess Speed':<16}: {v['excess']:.1f} km/h",
        f"{'Severity':<16}: {v['severity']}",
        "",
    ]


def _build_report_text(violations: list) -> str:
    lines = _build_summary_header(violations)

    for i, v in enumerate(violations, start=1):
        lines.extend(_build_violation_card(i, v))

    border = "=" * WIDTH
    lines.append(border)
    lines.append("Vehicle Speed Estimation & Counting System".center(WIDTH))
    lines.append(border)

    return "\n".join(lines) + "\n"