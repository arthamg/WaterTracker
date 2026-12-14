"""Streamlit interface for WaterTracker v1."""
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from monitor import track_video, combine, summarize, compare, synthetic_video

st.set_page_config(page_title="WaterTracker | Aquatic behavior", page_icon="🐟", layout="wide")
st.title("WaterTracker")
st.caption("COMPUTER VISION · AQUATIC BEHAVIOR · EXPERIMENTAL RESEARCH")
st.write("Upload a fixed-camera video of a single fish to measure swimming activity and spatial exploration. Compare the results with a known clean-water recording made using the same setup.")
st.warning("Research prototype — not a water-quality sensor. No ammonia, nitrate, pH, oxygen, or safe/unsafe water predictions. Continue normal water testing and husbandry.")
st.markdown("[Published research (IRJET, October 2025)](https://www.irjet.net/archives/V12/i10/IRJET-V12I10119.pdf) · [Source code](https://github.com/arthamg/WaterTracker)")

def crop_input(label):
    text=st.text_input(label,placeholder="x,y,width,height (optional)")
    if not text.strip():
        return None
    try:
        vals=tuple(int(x.strip()) for x in text.split(","))
        if len(vals)!=4 or min(vals[:2])<0 or min(vals[2:])<2:
            raise ValueError
        return vals
    except ValueError:
        raise ValueError("Crop must be four integers: x,y,width,height.")

def save_video(upload, path):
    if upload.size>100*1024**2:
        raise ValueError("Each uploaded video must be under 100 MB. Trim a representative clip first.")
    upload.seek(0)
    with open(path,"wb") as dest:
        shutil.copyfileobj(upload,dest)
    return path

source=st.radio("Input source",["Upload video","Synthetic software demo"],horizontal=True)
demo=source=="Synthetic software demo"
with st.sidebar:
    st.header("Analysis settings")
    mode="Single camera (2D)" if demo else st.radio("Camera configuration",["Single camera (2D)","Two cameras (approximate 3D)"])
    dual=mode.startswith("Two")
    seconds=st.slider("Maximum seconds per clip",10,120,30,5)
    area=st.number_input("Minimum foreground area (px²)",min_value=1,value=15)
    max_area=st.slider("Maximum foreground area (% of crop)",1,50,12)/100
    bins=st.selectbox("Grid divisions per axis",[3,4,5],index=0)
    st.caption("Fixed camera, one fish, stable lighting; crop out filters, reflections and moving plants.")
    if dual:
        offset=st.number_input("Side timestamp offset (seconds)",value=0.0,step=.05)
        axis=st.selectbox("Depth coordinate in side view",["x","y"])
        scale=st.number_input("Side-to-front pixel scale",min_value=.01,value=1.,step=.05)
        flip=st.checkbox("Reverse depth axis")
        aligned=st.checkbox("I verified synchronization, camera orientation and scale")
    else:
        offset,axis,scale,flip,aligned=0.,"x",1.,False,True
try:
    if demo:
        st.info("This demonstration uses artificial moving ellipses, not fish footage or experimental data.")
        restricted=st.checkbox("Use restricted-motion synthetic sample",value=True)
        front=side=None
        froi=sroi=None
    else:
        col1,col2=st.columns(2)
        with col1:
            front=st.file_uploader("Front or single-view recording",type=["mp4","mov","avi","mkv"],key="front")
            if front:
                st.caption(f"{front.name} · {front.size/1024**2:.1f} MB")
            froi=crop_input("Front crop")
        with col2:
            if dual:
                side=st.file_uploader("Synchronized side recording",type=["mp4","mov","avi","mkv"],key="side")
                sroi=crop_input("Side crop")
            else:
                side=sroi=None
                st.info("Single-camera mode measures a 2D projection. Two cameras are necessary for the approximate 3D method described in the paper.")
    ready=demo or (front is not None and (not dual or (side is not None and aligned)))
except ValueError as exc:
    st.error(str(exc))
    ready=False

if st.button("Analyze recording",type="primary",disabled=not ready):
    st.session_state.pop("analysis",None)
    bar=st.progress(0,text="Decoding video and tracking motion")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            if demo:
                fpath=synthetic_video(tmp/"demo.avi",seconds=seconds,restricted=restricted)
            else:
                fpath=save_video(front,tmp/("front"+Path(front.name).suffix))
            f,fm,preview=track_video(fpath,froi,seconds,area,max_area,
                  progress=lambda x:bar.progress(int(x*(50 if dual else 85))))
            settings={"front_roi":fm["roi"],"min_area":int(area),"max_area_fraction":float(max_area),
                      "source":"synthetic" if demo else "recorded_video"}
            if dual:
                spath=save_video(side,tmp/("side"+Path(side.name).suffix))
                s,sm,side_preview=track_video(spath,sroi,seconds,area,max_area,
                       progress=lambda x:bar.progress(50+int(x*35)))
                df,bounds=combine(f,s,fm,sm,offset,axis,scale,flip)
                settings.update(side_roi=sm["roi"],side_axis=axis,side_scale=scale,
                                flip_side=flip,side_offset=offset,side_fps=sm["fps"],
                                side_shape=[sm["width"],sm["height"]])
            else:
                df=f.iloc[fm["warmup_frames"]:].copy()
                bounds=[fm["width"],fm["height"]]
                side_preview=None
            df,grid,summary,acf=summarize(df,bounds,settings,bins)
            # Synthetic baseline is generated with the same parameters only for the software demo.
            synthetic_baseline=None
            if demo:
                bp=synthetic_video(tmp/"baseline.avi",seconds=seconds,restricted=False)
                b,bm,_=track_video(bp,None,seconds,area,max_area)
                _,_,synthetic_baseline,_=summarize(b.iloc[bm["warmup_frames"]:],
                    [bm["width"],bm["height"]],settings,bins)
            st.session_state["analysis"]={"df":df,"grid":grid,"summary":summary,"acf":acf,
                     "preview":preview,"side_preview":side_preview,"synthetic_baseline":synthetic_baseline}
            bar.progress(100,text="Analysis complete")
    except Exception as exc:
        bar.empty()
        st.error(f"Analysis failed: {exc}")

if "analysis" not in st.session_state:
    st.stop()

r=st.session_state["analysis"]
df,grid,s,acf=r["df"],r["grid"],r["summary"],r["acf"]
is_demo=s["settings"]["source"]=="synthetic"
st.divider()
st.subheader("Analysis results")
st.caption(("SYNTHETIC SOFTWARE DEMO · " if is_demo else "LAST ANALYZED RECORDING · ")+
           f'{s["dimensions"]}D · {s["duration_s"]:.1f} s · {s["fps"]:.1f} fps')
def fmt(n,suffix="",digits=1):
    return "Unavailable" if n is None else f"{n:,.{digits}f}{suffix}"
a,b,c,d=st.columns(4)
a.metric("Median speed",fmt(s["median_speed_px_s"]," px/s"))
b.metric("Spatial entropy",fmt(s["entropy"],digits=3))
c.metric("Observed distance",fmt(s["observed_distance_px"]," px",0))
d.metric("Valid tracking frames",f'{100*s["valid_fraction"]:.1f}%')
if not s["eligible"]:
    st.warning("Insufficient tracking or duration for a baseline comparison. Check the crop, lighting and foreground area settings. A low detection rate may include stationary fish.")
st.caption("Valid tracking frames is detector coverage, not accuracy or classifier confidence. Missing detections are not bridged when computing distance.")
with st.expander("Review tracking candidates",expanded=True):
    cols=st.columns(2) if r["side_preview"] is not None else [st.container()]
    for col,frame,label in zip(cols,[r["preview"],r["side_preview"]],["Front","Side"]):
        with col:
            if frame is not None:
                st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),caption=f"{label}: last detected foreground candidate and recent trail")
            else:
                st.warning("No foreground candidate was found.")
    st.caption("This is a sampled preview, not a guarantee of identity. Moving debris, shadows, or reflections can be mistaken for a fish.")

tabs=st.tabs(["Trajectory","Occupancy","Speed & turns","Temporal structure"])
valid=df[df.valid]
stride=max(1,len(valid)//15000)
v=valid.iloc[::stride]
with tabs[0]:
    if s["dimensions"]==3:
        fig=px.scatter_3d(v,x="x",y="y",z="z",color="t",color_continuous_scale="Viridis")
        fig.update_traces(marker=dict(size=2))
        fig.update_layout(scene=dict(xaxis_range=[0,s["bounds"][0]],yaxis_range=[0,s["bounds"][1]],
                                     zaxis_range=[0,s["bounds"][2]],aspectmode="data"))
    else:
        fig=px.scatter(v,x="x",y="y",color="t",color_continuous_scale="Viridis")
        fig.update_traces(marker=dict(size=4))
        fig.update_xaxes(range=[0,s["bounds"][0]])
        fig.update_yaxes(range=[s["bounds"][1],0],scaleanchor="x")
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Points colored by time, not a connected path across tracking gaps. Coordinates are pixels.")
with tabs[1]:
    choices={"XY (front)":grid if s["dimensions"]==2 else grid.sum(axis=2)}
    if s["dimensions"]==3:
        choices.update({"XZ":grid.sum(axis=1),"YZ":grid.sum(axis=0)})
    plane=st.selectbox("Projection",list(choices))
    st.plotly_chart(px.imshow(choices[plane].T,origin="upper",color_continuous_scale="Blues",
                            zmin=0,zmax=1,labels={"color":"Occupancy fraction"}),use_container_width=True)
    st.caption(f'Fixed {s["bins"]} bins per axis. Entropy is normalized by log({s["bins"]}**{s["dimensions"]}). 2D and 3D values are not interchangeable.')
with tabs[2]:
    st.plotly_chart(px.line(df.iloc[::max(1,len(df)//10000)],x="t",y="rolling_speed",
                       labels={"t":"Time (s)","rolling_speed":"3-second rolling speed (px/s)"}),use_container_width=True)
    st.plotly_chart(px.histogram(df,x="speed_px_s",nbins=50),use_container_width=True)
    st.plotly_chart(px.histogram(df,x="turn_deg",nbins=18),use_container_width=True)
with tabs[3]:
    st.plotly_chart(px.line(acf,x="lag_s",y="acf"),use_container_width=True)
    st.caption("Pair-count corrected speed autocorrelation; missed detections retain their time slots.")

st.subheader("Behavioral comparison")
baseline=r["synthetic_baseline"]
confirmed=False
if is_demo:
    st.caption("Comparison against a synthetic wide-motion reference, purely for software demonstration.")
    confirmed=True
else:
    st.write("Analyze a known clean-water recording using the same settings and export its summary. Upload that JSON here after analyzing the new recording.")
    ref=st.file_uploader("Clean-water baseline summary (JSON)",type=["json"],key="baseline")
    if ref:
        try:
            if ref.size>128*1024:
                raise ValueError("Baseline file too large.")
            baseline=json.loads(ref.getvalue())
            if not isinstance(baseline,dict):
                raise ValueError("Expected a summary object.")
        except (ValueError,TypeError) as exc:
            st.error(str(exc))
            baseline=None
    confirmed=st.checkbox("I reviewed both tracking outputs and confirm the same fish, crop, camera geometry, recording duration and settings.")
assessment=compare(s,baseline,confirmed)
st.info(assessment["label"]+" — "+assessment["reason"])
if "speed_change_pct" in assessment:
    x,y=st.columns(2)
    x.metric("Median speed relative to baseline",f'{assessment["speed_change_pct"]:+.1f}%')
    y.metric("Normalized entropy difference",f'{assessment["entropy_change"]:+.3f}')
st.caption("Illustrative rules: ±25% median speed or ±0.10 normalized entropy. These thresholds are engineering choices, not validated scientific cutoffs. The 2025 paper is motivation, not a trained classifier. Water chemistry and safety cannot be inferred.")

st.subheader("Export analysis")
x,y=st.columns(2)
x.download_button("Download tracked coordinates and metrics",df.to_csv(index=False).encode(),
                  "watertracker_metrics.csv","text/csv")
y.download_button("Download summary / baseline JSON",json.dumps(s,indent=2),
                  "watertracker_summary.json","application/json")
