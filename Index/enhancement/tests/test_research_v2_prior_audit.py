import unittest
import numpy as np
import pandas as pd


class AuditArrayBoundary(unittest.TestCase):
    def test_explicit_array_preserves_exact_error_and_empty_identity(self):
        expected=np.array([0.,.125,.25]);actual=pd.Series(expected.copy())
        with self.assertRaises(TypeError):np.max(np.abs(expected-actual),initial=0)
        self.assertEqual(float(np.max(np.abs(expected-actual.to_numpy(float)),initial=0)),0.)
        actual.iloc[-1]+=.125
        self.assertEqual(float(np.max(np.abs(expected-actual.to_numpy(float)),initial=0)),.125)
        self.assertEqual(float(np.max(np.array([],dtype=float),initial=0)),0.)


if __name__=='__main__':unittest.main()
