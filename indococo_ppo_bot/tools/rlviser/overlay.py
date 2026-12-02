"""Burn the episode's event / reward payouts into the clip (ffmpeg drawtext), 1.5 s per label, one row per car."""
import json, subprocess, sys
ep, src, dst = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
names = [c["name"][:18] for c in ep["meta"]["cars"]]
font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
f = []
for e in ep["events"][:120]:
    txt = f"{names[e['car']]}: {e['term']}" + (f" +{e['value']}" if e.get('value') else "")
    txt = txt.replace(":", r"\:").replace("'", "")
    y = 30 + 34 * e["car"]
    col = "0x4da6ff" if ep["meta"]["cars"][e["car"]]["team"] == 0 else "0xff9a3c"
    f.append(f"drawtext=fontfile={font}:text='{txt}':x=w-tw-20:y={y}:fontsize=24:fontcolor={col}:box=1:boxcolor=black@0.5:enable='between(t,{e['t']:.2f},{e['t'] + 1.5:.2f})'")
f.append(f"drawtext=fontfile={font}:text='{ep['meta'].get('source','')[:60]}':x=20:y=h-40:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.4")
subprocess.run(["nice", "-n", "19", "ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", ",".join(f), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", dst], check=True)
print("wrote", dst)
