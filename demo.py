"""Generate clearly synthetic trajectory to exercise analysis; not research data."""
import argparse
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument("output",nargs="?",default="synthetic_trajectory.csv")
a=p.parse_args()
t=np.arange(0,120,1/30)
x=320+200*np.sin(t/8)
y=240+150*np.cos(t/11)
z=320+180*np.sin(t/13)
pd.DataFrame({"t":t,"x":x,"y":y,"z":z}).to_csv(a.output,index=False)
print("Synthetic demonstration only:",a.output)
