import tempfile
import unittest
from pathlib import Path

import torch

import byte_lm as run


class Check(unittest.TestCase):
    def test_future_bytes(self):
        for shared in (False,True):
            model=run.LM(32,shared).eval()
            x=torch.arange(run.LENGTH)[None,:] % 256
            y=x.clone()
            y[:,54:] ^= 1
            with torch.no_grad():
                torch.testing.assert_close(model(x)[:,:54],model(y)[:,:54],atol=1e-6,rtol=0)

    def test_split_collision(self):
        with tempfile.TemporaryDirectory() as dest:
            for split in ("train","validation","test"):
                (Path(dest)/(split+".parquet")).write_bytes(b"same")
            with self.assertRaises(ValueError):
                run.corpus(Path(dest))

    def test_uniform(self):
        net=run.LM(32, True)
        with torch.no_grad():
            net.head.weight.zero_()
        data=torch.arange(run.LENGTH*2+1)%256
        with torch.autocast("cuda",enabled=False):
            self.assertAlmostEqual(run.bpb(net,data),8.,places=5)


if __name__=="__main__":
    unittest.main()
