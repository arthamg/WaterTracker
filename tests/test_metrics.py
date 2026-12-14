import tempfile
import unittest
import numpy as np
import pandas as pd
from watertracker import fuse, occupancy, autocorrelation, analyze

class MetricsTests(unittest.TestCase):
    def test_entropy_uniform_and_concentrated(self):
        points=np.array(list(np.ndindex(3,3,3)),float)+.5
        bounds=(0,3,0,3,0,3)
        _,e,_=occupancy(points,bounds)
        self.assertAlmostEqual(e,1)
        _,e,_=occupancy(points[:1],bounds)
        self.assertAlmostEqual(e,0)

    def test_fusion_offset_and_missing(self):
        front=pd.DataFrame({"t":[0.,1.,2.],"x":[1,2,3],"y":[4,5,6]})
        side=pd.DataFrame({"t":[.5,1.5,2.5],"x":[7,np.nan,9]})
        p=fuse(front,side,offset=-.5,tolerance=.01)
        self.assertEqual(p.z.iloc[0],7)
        self.assertFalse(p.valid.iloc[1])
        self.assertEqual(p.z.iloc[2],9)

    def test_acf_zero_lag(self):
        self.assertAlmostEqual(autocorrelation([1,2,3,4],2)[0],1)

    def test_distance_does_not_bridge_missing_frames(self):
        p=pd.DataFrame({"t":[0.,1.,2.,3.,4.],"x":[0,1,np.nan,3,4],
                        "y":[0,0,np.nan,0,0],"z":[0,0,np.nan,0,0]})
        with tempfile.TemporaryDirectory() as d:
            s=analyze(p,(0,5,-1,1,-1,1),d)
            self.assertEqual(s["valid_steps"],2)
            self.assertAlmostEqual(s["distance_px_observed"],2)
            self.assertAlmostEqual(s["median_speed_px_s"],1)

if __name__=="__main__":
    unittest.main()
