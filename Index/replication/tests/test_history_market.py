import pandas as pd

from index_build.history_market import quote_frame,unit_certificate


def test_lot_and_amount_units_are_verified_on_distinct_controls_not_ticker_prefix():
    rows=[['2007-04-19','8','8','8','8','100.12',{},'0','1.23'],['2007-04-20','8','8','8','8','200.50',{},'0','2.45']]
    independent=quote_frame(rows)
    native=pd.DataFrame(dict(trade_date=['2007-04-19','2007-04-20'],open=[8,8],high=[8,8],low=[8,8],close=[8,8],
        volume=[10012,20050],amount=[12340,24480],observed_trade=[True,True]))
    certificate=unit_certificate(native,independent)
    assert certificate['unit_proved'] and certificate['volume_multiplier']==100 and certificate['amount_multiplier']==10000
    assert not unit_certificate(native.iloc[:1],independent)['unit_proved']


def test_conflicting_units_are_rejected_instead_of_selecting_a_majority():
    rows=[['2007-04-19','8','8','8','8','100',{},'0','1'],['2007-04-20','8','8','8','8','200',{},'0','2'],
          ['2007-04-23','8','8','8','8','300',{},'0','3'],['2007-04-24','8','8','8','8','400',{},'0','4']]
    independent=quote_frame(rows)
    native=pd.DataFrame(dict(trade_date=[r[0] for r in rows],open=[8]*4,high=[8]*4,low=[8]*4,close=[8]*4,
        volume=[10000,20000,300,400],amount=[10000,20000,30000,40000],observed_trade=[True]*4))
    assert not unit_certificate(native,independent)['unit_proved']


def test_hfq_cash_translation_makes_close_ratios_invalid_even_without_an_action():
    from index_build.history_market import affine_quote_certificate
    raw=[['2007-04-19','8.15','7.72','8.35','7.51'],['2007-04-20','7.73','8.23','8.29','7.73']]
    adjusted=[['2007-04-19','33.97','31.68','35.03','30.57'],['2007-04-20','31.74','34.39','34.71','31.74']]
    proof=affine_quote_certificate(raw,adjusted)
    assert proof['compatible'] and abs(proof['intercept'])>1
    assert abs((31.68/7.72)/(34.39/8.23)-1)>.01
    adjusted[1][2]='99.99'
    assert not affine_quote_certificate(raw,adjusted)['compatible']
