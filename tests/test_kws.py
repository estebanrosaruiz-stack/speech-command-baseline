import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from kws.audio import features, read_wav
from kws.dataset import splits, LABELS, synthetic
from kws.train import train_and_evaluate
import joblib

class AudioTests(unittest.TestCase):
    def test_feature_shape_and_silence(self):
        for x in (np.zeros(16000), np.ones(420), np.zeros(21000)):
            f=features(x)
            self.assertEqual(f.shape,(256,))
            self.assertTrue(np.all(np.isfinite(f)))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            features(np.array([]))
    def test_stereo_resampling(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.wav"
            wavfile.write(p,8000,np.ones((8000,2),dtype=np.int16)*1000)
            self.assertEqual(read_wav(p).shape,(16000,))
    def test_training_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            data = synthetic(n=3)
            metrics = train_and_evaluate(data, output, "synthetic_tones")
            bundle = joblib.load(output / "model.joblib")
            predictions = bundle["model"].predict(data["test"][0])
            self.assertEqual(len(predictions), 21)
            self.assertEqual(metrics["mode"], "synthetic_tones")
            self.assertTrue((output / "confusion.csv").is_file())
    def test_official_splits(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for label in LABELS:
                name="cat" if label=="unknown" else label
                (root/name).mkdir()
                for speaker in ("a","b","c"):
                    (root/name/f"{speaker}_nohash_0.wav").touch()
            for s,sp in (("validation_list","b"),("testing_list","c")):
                (root/f"{s}.txt").write_text("\n".join(f"{'cat' if l=='unknown' else l}/{sp}_nohash_0.wav" for l in LABELS))
            groups=splits(root,1)
            self.assertEqual(len(groups["train"]),7)
            self.assertTrue(all(p.name.startswith("a") for p,_ in groups["train"]))
            self.assertTrue(all(p.name.startswith("b") for p,_ in groups["val"]))
if __name__=="__main__":
    unittest.main()
