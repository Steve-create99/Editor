# Editor — Video Editing Studio

## Folders
| Folder | Purpose |
|---|---|
| `input/` | Raw footage you bring in |
| `downloads/` | Videos fetched with yt-dlp |
| `transcripts/` | Whisper output (.srt / .vtt / .txt / .words.json) |
| `projects/` | Per-video working files (scene splits, cut lists) |
| `motion/` | HyperFrames motion-graphics projects (`motion/starter` is a blank template) |
| `assets/` | `music/`, `sfx/`, `fonts/`, `images/` |
| `exports/` | Finished renders |
| `scripts/` | Helper scripts |

## Installed tools
- **ffmpeg** (with libass, drawtext): cut, trim, convert, mix, burn subtitles
- **openai-whisper** + **faster-whisper** (CPU, int8): transcription with word timestamps. Models cached: whisper `base`, faster-whisper `base`, `small`
- **yt-dlp**: downloading videos
- **HyperFrames** (`npx hyperframes`): HTML/GSAP motion graphics rendered to MP4
- **MoviePy, PySceneDetect, OpenCV, pydub, Pillow, ffmpeg-python, srt**: Python editing toolkit

Activate the Python env: `source .venv/bin/activate`

## Helper scripts
```bash
scripts/download.sh <url>                       # best-quality MP4 + auto subs -> downloads/
python scripts/transcribe.py <media> [--model small|medium|large-v3] [--language en]
scripts/burn_subs.sh <video> <subs.srt> [out]   # hard-code captions -> exports/
scripts/scenes.sh <video>                       # detect cuts, split into clips -> projects/<name>/scenes
scripts/silence_cut.sh <media> [-35] [0.6]      # list silences for jump cuts
scripts/new_motion.sh <name> [--video f.mp4] [--resolution portrait]
```
Render a motion project: `cd motion/<name> && npx hyperframes render -o ../../exports/<name>.mp4`

## Notes
- No GPU here: Whisper runs on CPU. `small` is a good speed/accuracy balance; `large-v3` is most accurate but slow.
- Network: Whisper/Hugging Face hosts are allowed. YouTube and other video sites are **not** allowed yet, so
  `yt-dlp` will be blocked until network access is widened in the environment settings.

## Downloading from YouTube / Vimeo
These sites block downloads from cloud servers ("Sign in to confirm you're not a bot").
1. In your browser, install a "Get cookies.txt LOCALLY" extension and export cookies while logged in to the site.
2. Upload the file into this folder as `cookies.txt` (it is git-ignored, so it never goes to GitHub).
3. `scripts/download.sh <url>` picks it up automatically.
Tip: use a spare account, since cookies give access to that account.

## Instagram skills
`.claude/skills/ig-*` are the 13 Instagram skills from
[Jakeschincariol/instagram-agent-skill](https://github.com/Jakeschincariol/instagram-agent-skill) (MIT licence).
Open a Claude Code session in this repo and they load automatically: `/ig-reel`, `/ig-caption`, `/ig-viral`,
`/ig-repurpose`, `/ig-carousel`, `/ig-story`, `/ig-plan`, `/ig-profile`, `/ig-audit`, `/ig-comment`, `/ig-reply`,
`/ig-dm`, `/ig-human`. Fill in `templates/voice.md` with your own voice so scripts sound like you.
