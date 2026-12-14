"""Real video smoke test using Oxford Detect+Track evaluation set (CC BY-NC 4.0).
No water-quality labels; foreground coverage is not identity accuracy.
Run separately from unit tests; no external data is redistributed.
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
import tempfile
import cv2
from monitor import track_video, summarize, compare

URL="https://thor.robots.ox.ac.uk/~vgg/data/fish/fish-tank-obstacles-eval-15.zip"
SOURCE="Dutta et al. (2025), Detect+Track, Royal Society Open Science, https://doi.org/10.1098/rsos.242086"
def main():
    cv2.setNumThreads(2)
    out=Path("real-video-results")
    out.mkdir(exist_ok=True)
    report=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        archive=tmp/"eval.zip"
        req=urllib.request.Request(URL,headers={"User-Agent":"WaterTracker-research-smoke-test/1.0"})
        with urllib.request.urlopen(req,timeout=90) as src, archive.open("wb") as dst:
            while True:
                b=src.read(1024*1024)
                if not b: break
                dst.write(b)
                if dst.tell()>100*1024**2: raise RuntimeError("Dataset download exceeds expected limit")
        with zipfile.ZipFile(archive) as z:
            videos=sorted([v for v in z.infolist() if v.filename.lower().endswith((".mp4",".avi",".mov",".mkv"))],key=lambda v:v.filename)
            if not videos: raise RuntimeError("No videos in dataset archive")
            print("Found",len(videos),"videos",flush=True)
            for i,entry in enumerate(videos[:5]):
                path=tmp/("sample"+Path(entry.filename).suffix)
                path.write_bytes(z.read(entry))
                try:
                    df,m,preview=track_video(path,max_seconds=30)
                    df,_,s,_=summarize(df.iloc[m["warmup_frames"]:],[m["width"],m["height"]])
                    row={"file":entry.filename,**s,"assessment":compare(s,None)["label"]}
                    if preview is not None:
                        cv2.imwrite(str(out/f"candidate_{i}.jpg"),preview)
                    df.to_csv(out/f"trajectory_{i}.csv",index=False)
                except Exception as exc:
                    row={"file":entry.filename,"error":str(exc)}
                print(json.dumps(row),flush=True)
                report.append(row)
    (out/"report.json").write_text(json.dumps({"source":SOURCE,"license":"CC BY-NC 4.0","dataset":URL,"selection":"first five videos in filename order; first 30 seconds max","results":report},indent=2))
    if not any("valid_fraction" in r for r in report):
        raise RuntimeError("No video yielded a metric report")
if __name__=="__main__":
    main()
