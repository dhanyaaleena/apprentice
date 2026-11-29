"""Narration audio for the demo video: one clip per line of narration.json, and their lengths.

    python scripts/demo/voice.py <work dir> [voice]

Uses macOS's `say` (free, local). Writes <work>/voice/nNN.aiff and <work>/durations.json, which
record.mjs reads so each caption waits for its line. Any installed voice works, e.g. an Enhanced or
Premium one from System Settings > Accessibility > Spoken Content.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = "178"  # words per minute


def duration(path: Path) -> float:
    out = subprocess.run(["afinfo", str(path)], capture_output=True, text=True, check=True).stdout
    line = next(x for x in out.splitlines() if "estimated duration" in x)
    return float(line.split(":")[1].split()[0])


def main() -> None:
    work = Path(sys.argv[1])
    voice = sys.argv[2] if len(sys.argv) > 2 else "Samantha"
    lines = json.loads((HERE / "narration.json").read_text())
    (work / "voice").mkdir(parents=True, exist_ok=True)
    durations = []
    for i, text in enumerate(lines):
        clip = work / "voice" / f"n{i:02d}.aiff"
        for attempt in range(3):  # `say` occasionally hangs; a stuck call is retried
            try:
                cmd = ["say", "-v", voice, "-r", RATE, "-o", str(clip), text]
                subprocess.run(cmd, check=True, timeout=60)
                break
            except subprocess.TimeoutExpired:
                if attempt == 2:
                    raise
        durations.append(round(duration(clip), 3))
    (work / "durations.json").write_text(json.dumps(durations))
    print(f"{len(lines)} lines, {sum(durations):.0f}s of speech, voice {voice}")


if __name__ == "__main__":
    main()
