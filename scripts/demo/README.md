# Demo video

A narrated, captioned tour of the dashboard (about 4 minutes), recorded in headless Chrome.

```
make demo-video                          # the public site, the default voice
make demo-video DEMO_URL=http://127.0.0.1:8765/ VOICE="Ava (Premium)"
```

Writes `media/larkspur-demo.mp4` (gitignored); the working files go to `media/demo-build/`.
Needs macOS (`say` for the voice), Google Chrome, and Node 20+; the first run installs
`puppeteer-core` and `ffmpeg-static` into `scripts/demo/node_modules`. No model calls, no cost.

| File | What it does |
| --- | --- |
| `narration.json` | The spoken script, one line per caption plus the title and end cards |
| `voice.py` | One audio clip per line with macOS `say`, and their lengths |
| `record.mjs` | Drives the tour; each caption waits for its line; saves timestamped frames |
| `build.py` | Frames to video, clips placed at their caption times, joined into one MP4 |

To change the story, edit the captions in `record.mjs` and the matching lines in
`narration.json` (same order). Recording a live site shows any badge the host adds (Netlify's
free plan adds one); `make site` and a local `python -m http.server` in `site/` avoids it.
