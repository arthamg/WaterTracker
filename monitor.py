"""Video upload analysis for WaterTracker v1. Experimental, not a chemical sensor."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from watertracker import fuse, autocorrelation

VERSION = "1.0"
MIN_SECONDS = 10
MIN_COVERAGE = 0.65

def track_video(path, roi=None, max_seconds=120, min_area=15, max_area_fraction=.12,
                progress=None):
    """Decode a fixed-camera clip, preserving frame slots for missed detections.
    Returns a cropped preview with detected centroid trail and metadata.
    Coordinates remain in native crop pixels (no hidden resize).
    """
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or fps > 240:
            raise ValueError("Cannot decode video or invalid frame rate.")
        if not 1 <= max_seconds <= 120:
            raise ValueError("Clip limit must be between 1 and 120 seconds.")
        bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        warmup = round(fps)
        limit = int(max_seconds * fps)
        rows, preview, shape, trail = [], None, None, []
        for i in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            if roi:
                x,y,w,h = map(int,roi)
                if min(x,y)<0 or min(w,h)<2 or x+w>frame.shape[1] or y+h>frame.shape[0]:
                    raise ValueError("Crop must lie within the video.")
                frame = frame[y:y+h,x:x+w]
            h,w = frame.shape[:2]
            if shape is None:
                shape = (w,h)
            if (w,h) != shape:
                raise ValueError("Frame dimensions changed during recording.")
            mask = bg.apply(frame)
            mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
            mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
            contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            valid = [c for c in contours if min_area <= cv2.contourArea(c) <= w*h*max_area_fraction]
            cx=cy=np.nan
            if i>=warmup and valid:
                c=max(valid,key=cv2.contourArea)
                m=cv2.moments(c)
                if m["m00"]:
                    cx,cy=m["m10"]/m["m00"],m["m01"]/m["m00"]
                    trail.append((int(cx),int(cy)))
                    trail=trail[-60:]
                    preview=frame.copy()
                    if len(trail)>1:
                        cv2.polylines(preview,[np.asarray(trail,np.int32)],False,(90,220,240),2)
                    cv2.drawContours(preview,[c],-1,(70,220,90),2)
                    cv2.circle(preview,trail[-1],5,(70,220,90),-1)
                    cv2.putText(preview,"Foreground candidate",(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(70,220,90),2)
            else:
                trail=[]
            rows.append((i,i/fps,cx,cy))
            if progress and i % max(1,round(fps))==0:
                progress(min(i/limit,1.0))
        if len(rows)<2:
            raise ValueError("Video contains fewer than two decoded frames.")
        if progress:
            progress(1.0)
        return pd.DataFrame(rows,columns=["frame","t","x","y"]), {
            "fps":fps,"width":shape[0],"height":shape[1],"warmup_frames":warmup,
            "duration_s":len(rows)/fps,"frames":len(rows),"roi":list(roi) if roi else None,
            "min_area":min_area,"max_area_fraction":max_area_fraction
        }, preview
    finally:
        cap.release()

def combine(front, side, fm, sm, offset=0., side_axis="x", side_scale=1., flip_side=False):
    """Approximate XYZ, only with synchronized, perpendicular matched camera views."""
    if not np.isfinite(side_scale) or side_scale<=0:
        raise ValueError("Side scale must be positive.")
    depth = sm["width"] if side_axis=="x" else sm["height"]
    df=fuse(front,side,offset=offset,side_axis=side_axis,
            flip_side=depth if flip_side else None,side_scale=side_scale)
    # Trim to time overlap; never extrapolate. Retain failed detections inside overlap.
    start=max(front.t.iloc[0]+fm["warmup_frames"]/fm["fps"],
              side.t.iloc[0]+offset+sm["warmup_frames"]/sm["fps"])
    end=min(front.t.iloc[-1],side.t.iloc[-1]+offset)
    df=df[(df.t>=start)&(df.t<=end)].reset_index(drop=True)
    return df,[fm["width"],fm["height"],depth*side_scale]

def summarize(df, bounds, settings=None, bins=3):
    """Calculate dimension-specific occupancy and gap-safe movement metrics."""
    dimensions=len(bounds)
    if dimensions not in (2,3) or bins<2 or not np.isfinite(bounds).all() or min(bounds)<=0:
        raise ValueError("Invalid tank bounds.")
    axes=["x","y","z"][:dimensions]
    df=df.sort_values("t").reset_index(drop=True).copy()
    p=df[axes].to_numpy(dtype=float, copy=True)
    t=df.t.to_numpy(float)
    dt=np.diff(t)
    if len(t)<2 or not np.isfinite(t).all() or np.any(dt<=0):
        raise ValueError("Not enough overlapping frames with increasing timestamps.")
    nominal=float(np.median(dt))
    valid=np.isfinite(p).all(axis=1)&((p>=0)&(p<=np.array(bounds))).all(axis=1)
    p[~valid]=np.nan
    df[axes]=p
    step_ok=valid[:-1]&valid[1:]&(dt<=1.5*nominal)
    delta=np.diff(p,axis=0)
    lengths=np.where(step_ok,np.linalg.norm(delta,axis=1),np.nan)
    speed=np.r_[np.nan,lengths/dt]
    df["speed_px_s"]=speed
    df["valid"]=valid
    df["rolling_speed"]=pd.Series(speed).rolling(max(1,round(3/nominal)),min_periods=1).mean()
    counts=np.histogramdd(p[valid],bins=bins,range=[(0,b) for b in bounds])[0]
    prob=counts/counts.sum() if counts.sum() else np.zeros_like(counts)
    nz=prob[prob>0]
    entropy=float(-np.sum(nz*np.log(nz))/np.log(bins**dimensions)) if nz.size else None
    good=speed[np.isfinite(speed)]
    median=float(np.median(good)) if good.size else None
    mean=float(np.mean(good)) if good.size else None
    turns=np.full(len(t),np.nan)
    if len(t)>2:
        a,b=delta[:-1],delta[1:]
        denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        ok=step_ok[:-1]&step_ok[1:]&(denom>0)
        cos=np.divide(np.sum(a*b,axis=1),denom,out=np.full(len(a),np.nan),where=ok)
        turns[1:-1]=np.degrees(np.arccos(np.clip(cos,-1,1)))
    df["turn_deg"]=turns
    acf=autocorrelation(speed,min(round(5/nominal),len(t)-1))
    duration=float(t[-1]-t[0]+nominal)
    coverage=float(valid.mean())
    summary={"version":VERSION,"dimensions":dimensions,"bounds":[float(b) for b in bounds],
             "bins":bins,"fps":round(1/nominal,4),"duration_s":duration,
             "valid_fraction":coverage,"valid_steps":int(step_ok.sum()),
             "median_speed_px_s":median,"mean_speed_px_s":mean,"entropy":entropy,
             "observed_distance_px":float(np.nansum(lengths)),"settings":settings or {},
             "eligible":bool(duration>=MIN_SECONDS and coverage>=MIN_COVERAGE and good.size>=30),
             "units":"cropped-image pixels; not physical distance"}
    return df,prob,summary,pd.DataFrame({"lag_s":np.arange(len(acf))*nominal,"acf":acf})

def compare(current, baseline, confirmed=False):
    """Descriptive comparison, not a diagnostic or trained classifier."""
    def result(label,reason,**kw):
        return dict(label=label,reason=reason,**kw)
    if not baseline:
        return result("No baseline","Analyze a known clean-water recording from the same fish and setup.")
    if not confirmed:
        return result("Review required","Confirm identical fish, camera geometry, crop and recording conditions, and inspect tracking.")
    try:
        for k in ("version","dimensions","bounds","bins","settings"):
            if current[k]!=baseline[k]:
                return result("Incompatible baseline",f"Analysis setting differs: {k}.")
        if not (current["eligible"] and baseline["eligible"]):
            return result("Insufficient tracking","Both clips need at least 10 seconds, 65% valid frames and 30 valid steps.")
        for k in ("fps","duration_s"):
            if abs(current[k]/baseline[k]-1) > .10:
                return result("Incompatible baseline",f"{k} differs by more than 10%.")
        b=float(baseline["median_speed_px_s"])
        e=float(baseline["entropy"])
        s=float(current["median_speed_px_s"])
        ce=float(current["entropy"])
        if not np.isfinite([b,e,s,ce]).all() or b<=0 or not (0<=e<=1.000001 and 0<=ce<=1.000001):
            raise ValueError("Invalid baseline metrics")
        speed_change=(s/b-1)*100
        entropy_change=ce-e
    except (KeyError,TypeError,ValueError,ZeroDivisionError):
        return result("Invalid baseline","Use a baseline JSON exported by this version of WaterTracker.")
    if speed_change>=25 and entropy_change<=-.10:
        label="Faster movement / reduced exploration"
        reason="Both changes follow the direction reported in the pilot study, but do not establish water quality."
    elif abs(speed_change)>=25 or abs(entropy_change)>=.10:
        label="Behavior differs from baseline"
        reason="One or more metrics exceed illustrative comparison thresholds."
    else:
        label="No large change detected"
        reason="Neither metric crosses the illustrative thresholds. This does not establish that water is safe."
    return result(label,reason,speed_change_pct=speed_change,entropy_change=entropy_change)

def synthetic_video(path, seconds=15, fps=20, restricted=False):
    """Artificial moving ellipse. No real fish or experimental claims."""
    w,h=320,240
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
    if not writer.isOpened():
        raise RuntimeError("Could not create synthetic video")
    try:
        for i in range(round(seconds*fps)):
            t=i/fps
            frame=np.full((h,w,3),35,np.uint8)
            if t>=1.25:
                x=int(160+(38 if restricted else 120)*np.sin(t*(4 if restricted else 1.2)))
                y=int(120+(26 if restricted else 85)*np.cos(t*(3 if restricted else 1.0)))
                cv2.ellipse(frame,(x,y),(13,6),0,0,360,(220,220,220),-1)
            writer.write(frame)
    finally:
        writer.release()
    return Path(path)
