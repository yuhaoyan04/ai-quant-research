from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from overlay_other_holder_event_roles import check_role

ROW=dict(instrument_id='sh.600691',target='2015-07-09',literal_source_clause='每10股转增3.2股',direct_positive_per_ten='3.2')
TEXT='证券代码600691 除阳煤集团外的公司其他股东，每10股转增3.2股。2015年7月10日上市。'


def test_direct_eligible_ratio_and_listing():
    check_role(ROW,TEXT)


@pytest.mark.parametrize('from_,to',[('600691','600755'),('3.2','19.68'),('除阳煤集团外','仅阳煤集团'),
                                     ('2015年7月10日','2015年7月9日')])
def test_wrong_denominator_class_security_or_date(from_,to):
    with pytest.raises(ValueError):check_role(ROW,TEXT.replace(from_,to))


def test_voluntary_subscription_cannot_be_free_bonus():
    row=dict(instrument_id='sz.000898',target='2007-10-18',literal_source_clause='认购',direct_positive_per_ten='2.2')
    with pytest.raises(ValueError):check_role(row,'000898认购')


def test_capital_reduction_and_earlier_cash_require_both_roles():
    from overlay_other_holder_event_roles import check_related_sources
    check_related_sources('sz.000887',['每10股将减少为3.2665股，全体股东每10股减6.7335股'])
    with pytest.raises(ValueError):
        check_related_sources('sz.000887',['全体股东每10股减6.7335股'])
    with pytest.raises(ValueError):
        check_related_sources('sh.600755',['每股派发现金红利0.10元'])
