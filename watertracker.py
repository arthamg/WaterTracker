"""WaterTracker: reconstructed two-view pipeline, not original 2025 code."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def track(video, output, roi=None, min_area=20, max_area=10000, warmup=60):
    """Track largest qualifying foreground contour. Missing detections stay NaN."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Video has no valid frame rate")
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25,
                                          detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rows = []
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if roi:
                x, y, w, h = roi
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                    raise ValueError("ROI outside video frame")
                frame = frame[y:y+h, x:x+w]
            mask = bg.apply(frame)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
            cx = cy = area = np.nan
            if candidates and i >= warmup:
                c = max(candidates, key=cv2.contourArea)
                m = cv2.moments(c)
                if m["m00"]:
                    cx, cy = m["m10"]/m["m00"], m["m01"]/m["m00"]
                    area = cv2.contourArea(c)
            rows.append((i, i/fps, cx, cy, area))
            i += 1
    finally:
        cap.release()
    if not rows:
        raise ValueError("No video frames decoded")
    df = pd.DataFrame(rows, columns=["frame","t","x","y","area"])
    df.to_csv(output, index=False)
    return df


def fuse(front, side, offset=0, side_axis="x", tolerance=None,
         flip_front_y=None, flip_side=None, side_scale=1.0):
    """Nearest-time match; offset is added to side time. Pixel coordinates only."""
    if side_axis not in ("x", "y") or side_scale <= 0:
        raise ValueError("Invalid side axis or scale")
    f = front[["t","x","y"]].sort_values("t").copy()
    s = side[["t",side_axis]].sort_values("t").rename(columns={side_axis:"z"}).copy()
    if f.empty or s.empty or f.t.duplicated().any() or s.t.duplicated().any():
        raise ValueError("Input timestamps must be nonempty and unique")
    if not np.isfinite(f.t).all() or not np.isfinite(s.t).all():
        raise ValueError("Invalid timestamps")
    s["t"] += offset
    s["side_t"] = s.t
    if tolerance is None:
        dt = np.diff(s.t)
        if not len(dt):
            raise ValueError("Specify tolerance for a one-frame side recording")
        tolerance = float(np.median(dt)) * .51
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    p = pd.merge_asof(f, s, on="t", direction="nearest", tolerance=tolerance)
    if flip_front_y is not None:
        p["y"] = flip_front_y - p.y
    if flip_side is not None:
        p["z"] = flip_side - p.z
    p["z"] *= side_scale
    p["valid"] = np.isfinite(p[["x","y","z"]]).all(axis=1)
    p["alignment_error_s"] = (p.t - p.side_t).abs()
    return p


def occupancy(points, bounds, bins=3):
    """Fixed common tank bounds; reject points outside rather than silently clip."""
    p = np.asarray(points, dtype=float)
    p = p[np.isfinite(p).all(axis=1)]
    b = np.asarray(bounds, dtype=float).reshape(3,2)
    if not np.isfinite(b).all() or np.any(b[:,1] <= b[:,0]) or bins < 2:
        raise ValueError("Invalid tank bounds or grid size")
    inside = ((p >= b[:,0]) & (p <= b[:,1])).all(axis=1)
    counts = np.histogramdd(p[inside], bins=bins, range=b.tolist())[0]
    total = counts.sum()
    prob = counts / total if total else np.zeros_like(counts)
    nonzero = prob[prob > 0]
    entropy = float(-np.sum(nonzero*np.log(nonzero))/np.log(bins**3)) if total else np.nan
    return prob, entropy, int((~inside).sum())


def autocorrelation(v, maxlag):
    """Pair-count corrected correlation; missing samples retain their time slots."""
    v = np.asarray(v, float)
    good = np.isfinite(v)
    if good.sum() < 2 or np.nanvar(v) == 0:
        return np.full(maxlag+1, np.nan)
    centered = v - np.nanmean(v)
    variance = np.nanvar(v)
    result = []
    for k in range(maxlag+1):
        a, b = (centered, centered) if k == 0 else (centered[:-k], centered[k:])
        mask = np.isfinite(a) & np.isfinite(b)
        result.append(np.mean(a[mask]*b[mask])/variance if mask.any() else np.nan)
    return np.asarray(result)


def analyze(df, bounds, out, bins=3, speed_fraction=.1):
    """Frame-resolved metrics. Steps never bridge missing observations or long gaps."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = df.sort_values("t").reset_index(drop=True).copy()
    t = df.t.to_numpy(float)
    p = df[["x","y","z"]].to_numpy(float)
    dt = np.diff(t)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(dt <= 0):
        raise ValueError("Need at least two strictly increasing finite timestamps")
    nominal = float(np.median(dt))
    if not np.allclose(dt, nominal, rtol=.05, atol=1e-6):
        raise ValueError("Analysis requires near-regular frame timestamps; preserve missing frames as NaN")
    fps = 1/nominal
    valid = np.isfinite(p).all(axis=1)
    delta = np.diff(p, axis=0)
    step_ok = valid[:-1] & valid[1:]
    length = np.where(step_ok, np.linalg.norm(delta, axis=1), np.nan)
    speed = np.r_[np.nan, length/dt]
    df["speed_px_s"] = speed
    df["rolling_speed_30s"] = pd.Series(speed).rolling(max(1,round(30*fps)),min_periods=1).mean()
    n = max(1,round(60*fps))
    straight = np.full(len(t), np.nan)
    if len(t) > n:
        path = pd.Series(np.r_[np.nan,length]).rolling(n,min_periods=n).sum().to_numpy()
        displacement = np.linalg.norm(p[n:] - p[:-n], axis=1)
        straight[n:] = np.divide(displacement, path[n:], out=np.full(len(displacement),np.nan),
                                 where=np.isfinite(path[n:]) & (path[n:]>0))
    df["straightness_60s"] = straight
    turns = np.full(len(t), np.nan)
    if len(t) >= 3 and np.isfinite(speed).any():
        a,b = delta[:-1],delta[1:]
        denom = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        # Original paper does not identify the reference for its 10% cutoff.
        # Reimplementation chooses 10% of median valid speed.
        threshold = speed_fraction*np.nanmedian(speed)
        ok = step_ok[:-1] & step_ok[1:] & (denom>0) & (speed[1:-1]>=threshold) & (speed[2:]>=threshold)
        cos = np.divide(np.sum(a*b,axis=1),denom,out=np.full(len(a),np.nan),where=ok)
        turns[1:-1] = np.degrees(np.arccos(np.clip(cos,-1,1)))
    df["turn_deg"] = turns
    grid, entropy, outside = occupancy(p,bounds,bins)
    maxlag = min(round(5*fps),len(t)-1)
    acf = autocorrelation(speed,maxlag)
    pd.DataFrame({"lag_s":np.arange(len(acf))/fps,"acf":acf}).to_csv(out/"acf.csv",index=False)
    np.save(out/"occupancy.npy",grid)
    df.to_csv(out/"metrics.csv",index=False)
    chunks=[]
    for chunk, group in df.groupby(((df.t-t[0])//300).astype(int)):
        _, e, _ = occupancy(group[["x","y","z"]].to_numpy(),bounds,bins)
        chunks.append({"chunk":int(chunk),"median_speed":group.speed_px_s.median(),
                       "entropy":e,"mean_straightness":group.straightness_60s.mean(),
                       "valid_frames":int(group[["x","y","z"]].notna().all(axis=1).sum())})
    pd.DataFrame(chunks).to_csv(out/"chunks.csv",index=False)
    def finite(x):
        return float(x) if np.isfinite(x) else None
    summary={"frames":len(df),"valid_fraction":float(valid.mean()),"out_of_bounds":outside,
             "fps":fps,"median_speed_px_s":finite(np.nanmedian(speed)) if np.isfinite(speed).any() else None,
             "mean_speed_px_s":finite(np.nanmean(speed)) if np.isfinite(speed).any() else None,
             "distance_px_observed":float(np.nansum(length)),"entropy":finite(entropy),
             "valid_steps":int(step_ok.sum()),"units":"pixels; approximate orthographic fusion",
             "bounds":list(bounds),"bins":bins,"turn_speed_fraction":speed_fraction}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot(df,grid,acf,fps,out)
    return summary


def plot(df, grid, acf, fps, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(subplot_kw={"projection":"3d"})
    stride = max(1,len(df)//20000)
    d=df.iloc[::stride]
    ax.scatter(d.x,d.y,d.z,c=d.t,s=1,cmap="viridis")
    ax.set(xlabel="X (px)",ylabel="Y (px)",zlabel="Z (px)",title="Approximate 3D trajectory")
    fig.savefig(out/"trajectory.png",dpi=150,bbox_inches="tight"); plt.close(fig)
    for col, name, ylabel in [("rolling_speed_30s","speed","px/s"),("straightness_60s","straightness","ratio")]:
        fig,ax=plt.subplots(); ax.plot(df.t,df[col],linewidth=.8); ax.set(xlabel="Time (s)",ylabel=ylabel,title=name)
        fig.savefig(out/(name+".png"),dpi=150,bbox_inches="tight"); plt.close(fig)
    for axis,name in [(2,"xy"),(1,"xz"),(0,"yz")]:
        fig,ax=plt.subplots(); im=ax.imshow(grid.sum(axis=axis).T,origin="lower",vmin=0)
        fig.colorbar(im,ax=ax,label="Occupancy fraction"); ax.set_title(name.upper()+" voxel marginal")
        fig.savefig(out/("occupancy_"+name+".png"),dpi=150,bbox_inches="tight"); plt.close(fig)
    fig,ax=plt.subplots(); ax.plot(np.arange(len(acf))/fps,acf); ax.set(xlabel="Lag (s)",ylabel="ACF")
    fig.savefig(out/"acf.png",dpi=150,bbox_inches="tight"); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(df.turn_deg.dropna(),bins=np.linspace(0,180,19)); ax.set(xlabel="Turn (degrees)",ylabel="Count")
    fig.savefig(out/"turns.png",dpi=150,bbox_inches="tight"); plt.close(fig)
    fig,ax=plt.subplots(); ax.hist(df.speed_px_s.dropna(),bins=50); ax.set(xlabel="Speed (px/s)",ylabel="Count")
    fig.savefig(out/"speed_distribution.png",dpi=150,bbox_inches="tight"); plt.close(fig)


def numbers(value, n, kind=float):
    v=tuple(kind(x) for x in value.split(","))
    if len(v)!=n:
        raise argparse.ArgumentTypeError(f"Expected {n} comma-separated numbers")
    return v


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("track"); a.add_argument("video"); a.add_argument("output")
    a.add_argument("--roi",type=lambda x:numbers(x,4,int))
    a.add_argument("--min-area",type=float,default=20); a.add_argument("--max-area",type=float,default=10000)
    a.add_argument("--warmup",type=int,default=60)
    a=sub.add_parser("fuse"); a.add_argument("front"); a.add_argument("side"); a.add_argument("output")
    a.add_argument("--side-offset",type=float,required=True); a.add_argument("--side-axis",choices=["x","y"],default="x")
    a.add_argument("--tolerance",type=float); a.add_argument("--flip-front-y",type=float); a.add_argument("--flip-side",type=float)
    a.add_argument("--side-scale",type=float,default=1)
    a=sub.add_parser("analyze"); a.add_argument("trajectory"); a.add_argument("output")
    a.add_argument("--bounds",type=lambda x:numbers(x,6),required=True); a.add_argument("--bins",type=int,default=3)
    a.add_argument("--turn-speed-fraction",type=float,default=.1)
    args=p.parse_args()
    if args.command=="track":
        track(args.video,args.output,args.roi,args.min_area,args.max_area,args.warmup)
    elif args.command=="fuse":
        f=fuse(pd.read_csv(args.front),pd.read_csv(args.side),args.side_offset,args.side_axis,args.tolerance,
               args.flip_front_y,args.flip_side,args.side_scale)
        f.to_csv(args.output,index=False)
    else:
        print(json.dumps(analyze(pd.read_csv(args.trajectory),args.bounds,args.output,args.bins,args.turn_speed_fraction),indent=2))


if __name__=="__main__":
    main()
