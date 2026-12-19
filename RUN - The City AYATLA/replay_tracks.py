"""Replay timestamped object_track JSON Lines through the production matcher."""
import argparse
import json
import math
from action_recognizer import OBJECT_TEMPLATE_FILE
from dollar1_recognizer import ObjectTrajectoryTracker, parse_object_track_message


def replay(lines):
    tracker = ObjectTrajectoryTracker(template_path=OBJECT_TEMPLATE_FILE)
    last = -math.inf
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("type") != "object_track" or "timestamp" not in msg:
            raise ValueError(f"Line {index}: expected timestamped object_track")
        now = float(msg["timestamp"])
        if not math.isfinite(now) or now < last:
            raise ValueError(f"Line {index}: use chronological seconds")
        yield from tracker.flush_stale(now)
        if not parse_object_track_message(msg) and msg.get("tracks") != []:
            raise ValueError(f"Line {index}: no usable coordinates")
        yield from tracker.ingest_message(msg)
        last = now
    if math.isfinite(last):
        yield from tracker.flush_stale(last + tracker.stale_seconds + 0.01)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--expect", nargs="+", help="accepted action names in order")
    args = parser.parse_args()
    found = []
    with open(args.file, encoding="utf-8-sig") as data:
        for result in replay(data):
            print(json.dumps(result.to_hub_message()))
            if result.accepted:
                found.append(result.action)
    print("Accepted:", found)
    if args.expect and args.expect != found:
        raise SystemExit("Expected " + str(args.expect))
