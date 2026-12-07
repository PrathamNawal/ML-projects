# How `demo.gif` was made

The GIF shows the Creator Momentum MCP App (`app/ui/app.html`) rendering real output from the live
service on 7 Dec 2026 (model `20261206-065903`, real data). The output comes from two tool calls:
`predict_video("O3b_fufRV2Q")` and `rising_videos(category="all", max_age_hours=48)`.

`host.html` is a minimal MCP Apps host. It replays the two prompts and serves each saved tool result
(`data.json`) to the app over the standard `ui/*` postMessage protocol, as an MCP client such as Claude does.
It is not Claude's interface, and it contains no connector URL or access token.

To re-record:

1. Copy `../../../app/ui/app.html` into this folder.
2. Run `python3 -m http.server 8790` here.
3. Run `node rec.js`. It writes a `.webm` to `vid/`.
4. Convert it:
   `ffmpeg -ss 0.5 -i vid/*.webm -vf "fps=8,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" ../demo.gif`
