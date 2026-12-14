import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from monitor import summarize, compare, track_video, synthetic_video, combine

class MonitorTests(unittest.TestCase):
    def test_2d_entropy_and_gap(self):
        df=pd.DataFrame({"t":[0.,1.,2.,3.,4.],"x":[0,1,np.nan,3,4],"y":[0,0,np.nan,0,0]})
        _,_,s,_=summarize(df,[5,5])
        self.assertEqual(s["dimensions"],2)
        self.assertEqual(s["valid_steps"],2)
        self.assertAlmostEqual(s["observed_distance_px"],2)
        self.assertFalse(s["eligible"])

    def test_uniform_grid_entropy(self):
        pts=np.array(list(np.ndindex(3,3)),float)+.5
        df=pd.DataFrame({"t":np.arange(len(pts)), "x":pts[:,0], "y":pts[:,1]})
        _,_,s,_=summarize(df,[3,3])
        self.assertAlmostEqual(s["entropy"],1.)

    def test_compatible_comparison(self):
        base=dict(version="1.0",dimensions=2,bounds=[320,240],bins=3,settings={},fps=20,
                  duration_s=15,eligible=True,median_speed_px_s=100,entropy=.8)
        current=dict(base,median_speed_px_s=150,entropy=.6)
        self.assertEqual(compare(current,base,True)["label"],"Faster movement / reduced exploration")
        self.assertEqual(compare(current,base,False)["label"],"Review required")
        self.assertEqual(compare(dict(current,dimensions=3),base,True)["label"],"Incompatible baseline")
        self.assertEqual(compare(dict(current,eligible=False),base,True)["label"],"Insufficient tracking")

    def test_synthetic_video_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=synthetic_video(Path(tmp)/"demo.avi",seconds=15)
            df,meta,preview=track_video(path,max_seconds=15)
            self.assertIsNotNone(preview)
            self.assertGreater(meta["frames"],250)
            _,_,s,_=summarize(df.iloc[meta["warmup_frames"]:],[meta["width"],meta["height"]])
            self.assertTrue(s["eligible"],s)
            self.assertGreater(s["median_speed_px_s"],0)
            p,bounds=combine(df,df,meta,meta)
            _,_,s3,_=summarize(p,bounds)
            self.assertEqual(s3["dimensions"],3)
            self.assertTrue(s3["eligible"],s3)

if __name__=="__main__":
    unittest.main()
