import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_alpha_shapes import normalize,monotone_with_ties


def test_monotone_check_reports_floating_tie_coalescence_without_inversion():
    base=np.array([-.4,0.,np.nextafter(0.,1.),.4,.9])
    mapped=normalize(base**3,base);report=monotone_with_ties(base,mapped)
    assert report['inversions']==0 and report['unique_values_coalesced']>=1
    assert report['collapsed_groups']>=1 and report['maximum_source_span_in_output_tie']>0


def test_monotone_check_detects_real_reversal_and_preserves_source():
    base=np.array([-1.,0.,1.]);before=base.copy();mapped=np.array([-1.,1.,0.])
    assert monotone_with_ties(base,mapped)['inversions']==1
    np.testing.assert_array_equal(base,before)
