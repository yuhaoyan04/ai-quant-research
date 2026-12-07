import numpy as np
import pytest
from quant_research.finance_subset import price_feature_indices,mature_indices,date_equal_weights


def test_feature_removal_is_semantic_and_keeps_original_column_order():
    assert price_feature_indices(['momentum','pe','volatility','roe'],['roe','pe']).tolist()==[0,2]
    with pytest.raises(ValueError): price_feature_indices(['a'],['missing'])


def test_purge_uses_label_maturity_not_just_feature_date():
    dates=['2023-12-18','2023-12-19','2023-12-20','2023-12-21']
    known=['2023-12-28','2023-12-29','2024-01-01','2024-01-02']
    assert mature_indices(dates,known,[1,2,3,4],'2010-01-01','2024-01-01').tolist()==[0,1]
    assert mature_indices(dates,known,[np.nan,2,3,4],'2010-01-01','2024-01-01').tolist()==[1]


def test_equal_date_weights_do_not_overweight_large_cross_sections():
    d=np.array(['2023-01-02','2023-01-03','2023-01-02','2023-01-02'],dtype='datetime64[D]')
    w=date_equal_weights(d)
    assert w.sum()==pytest.approx(4)
    assert w[d==d[0]].sum()==pytest.approx(w[d!=d[0]].sum())


def test_training_rejects_nonresearch_cutoff():
    with pytest.raises(ValueError): mature_indices(['2024-01-01'],['2024-01-10'],[1],'2010-01-01','2025-01-01')
