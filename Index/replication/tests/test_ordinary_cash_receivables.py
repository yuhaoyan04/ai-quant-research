from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from overlay_ordinary_cash_receivables import check_source

ROW=dict(instrument_id='sz.000157',ex_date='2019-08-05',cohort_trade_date='2019-08-05',registration_date='2019-08-02',
    scheduled_payment_date='2019-08-05',notice_date='2019-07-27',literal_amount='每10股派发现金红利人民币2.5元',
    currency='CNY',gross_cash_per_eligible_share='0.25',stock_zero_explicit='True')
TEXT='每10股派发现金红利人民币2.5元；H股股东分配方案另行实施，不送红股，不以公积金转增股本。除权时0.2348967元。'


def test_distinguish_eligible_shareholder_cash_from_ex_date_weighted_cash():
    assert check_source(ROW,TEXT) is True
    with pytest.raises(ValueError):
        check_source(dict(ROW,gross_cash_per_eligible_share='0.2348967'),TEXT)


@pytest.mark.parametrize('field,value', [('cohort_trade_date','2019-08-02'),('stock_zero_explicit','False'),('currency','HKD'),
                                        ('scheduled_payment_date','2019-08-02'),('notice_date','2019-08-05')])
def test_wrong_source_scope_rejected(field,value):
    with pytest.raises(ValueError):
        check_source(dict(ROW,**{field:value}),TEXT)


@pytest.mark.parametrize('remove',['不送红股，不以公积金转增股本','H股股东分配方案另行实施'])
def test_required_explicit_zero_and_excluded_holder_scope(remove):
    with pytest.raises(ValueError):
        check_source(ROW,TEXT.replace(remove,''))
