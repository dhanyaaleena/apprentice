"""Builds the narrated MP4 from record.mjs's timestamped frames and voice.py's clips.

    python scripts/demo/build.py <work dir> <out.mp4>

Three light steps (one combined pass ran out of memory): a silent video from the frames, each
shown until the next one's capture time; the narration track, each clip delayed to the moment its
caption appeared and padded to the video's length; then the two joined without re-encoding.
ffmpeg comes from the ffmpeg-static npm package installed next to this script.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FF = str(HERE / "node_modules" / "ffmpeg-static" / "ffmpeg")


def ff(*args: str) -> None:
    subprocess.run([FF, "-y", "-loglevel", "error", *args], check=True)


def main() -> None:
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    frames = work / "frames"
    meta = json.loads((frames / "frames.json").read_text())
    start, end, shots = meta["start"], meta["end"], meta["frames"]
    total = end - start

    # 1. silent video: each frame lasts until the next one was captured
    times = [0.0] + [max(0.0, f["t"] - start) for f in shots[1:]]
    rows = []
    for k, f in enumerate(shots):
        nxt = times[k + 1] if k + 1 < len(shots) else total
        rows += [f"file '{frames / f['file']}'", f"duration {max(nxt - times[k], 0.001):.4f}"]
    rows.append(f"file '{frames / shots[-1]['file']}'")  # the concat demuxer needs the last twice
    (frames / "list.txt").write_text("\n".join(rows) + "\n")
    silent = work / "silent.mp4"
    ff(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(frames / "list.txt"),
        "-vf",
        "fps=30,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        str(silent),
    )

    # 2. narration: each clip at the moment its caption appeared, padded to the video's length
    timeline = json.loads((work / "timeline.json").read_text())
    inputs: list[str] = []
    for e in timeline:
        inputs += ["-i", str(work / "voice" / f"n{e['i']:02d}.aiff")]
    parts = [
        f"[{k}:a]aresample=44100,adelay={int(e['t'] * 1000)}:all=1[a{k}]"
        for k, e in enumerate(timeline)
    ]
    mix = "".join(f"[a{k}]" for k in range(len(timeline)))
    mix += f"amix=inputs={len(timeline)}:normalize=0,apad=whole_dur={total:.3f}[aout]"
    voice = work / "voice.m4a"
    ff(
        *inputs,
        "-filter_complex",
        ";".join([*parts, mix]),
        "-map",
        "[aout]",
        "-t",
        f"{total:.3f}",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        str(voice),
    )

    # 3. join without re-encoding
    out.parent.mkdir(parents=True, exist_ok=True)
    ff(
        "-i",
        str(silent),
        "-i",
        str(voice),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(out),
    )
    print(f"{out}: {total:.0f}s, {len(shots)} frames, {len(timeline)} narration lines")


if __name__ == "__main__":
    main()
