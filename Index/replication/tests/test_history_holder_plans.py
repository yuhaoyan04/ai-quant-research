from decimal import Decimal
import pytest
from index_build.history_holder_plans import historical_holder_plan


def fixtures():
    return [
        ('closed_per_ten_stock_cash', '一、权益分派方案分配方案为向全体股东每10股送10股派1.20元人民币（含税，扣税后实际每10股送10股派0.08元）。二、权益分派日期', ('0.12','1','0')),
        ('two_leg_aggregate_cash_only', '差异化分红送转：否。二、分配方案登记在册的全体A股股东。每股派发现金红利人民币1.00元（含税）；每股派发现金人民币0.20元（含税）。两项合计派发现金红利1.20元（含税）。三、相关日期', ('1.20','0','0')),
        ('explicit_public_holder_cash_reserve_summary', '综上所述，登记在册的本公司除控股股东示例集团之外的全体股东，有权享有每10股派发现金红利5.29元（含税），转增20股。', ('0.529','0','2')),
        ('explicit_public_holder_cash_compensation', '无限售条件流通股股东实际每股可派发现金红利0.15596元（含税）。一、分红派息方案本年度不进行资本公积转增股本。以现金分红来补偿无限售条件流通股股东。每10股实际可派发现金股利1.5596元（含税）。二、保荐意见', ('0.15596','0','0')),
        ('declared_aggregate_interim_and_special_cash_only', '一、股息具体派发方案向全体股东每股派发中期现金红利及特别股息总计0.15元人民币（含税）。二、股权登记日。分派给本公司全体A股股东。', ('0.15','0','0')),
        ('asset_sale_and_annual_public_cash','二、利润分配方案每10股派送现金红利0.491元（含税）。新控制人认购股份不参与上述分配。每10股派送现金红利2.75元（含税）。三、股权登记日。对于居民企业股东（不含QFII），其现金红利所得税自行缴纳，实际派送现金红利为每10股人民币3.241元。',('0.3241','0','0')),
        ('transitional_and_annual_public_cash','向除示例集团外的其他股东每股派发现金红利0.101元（含税）。二、2008年度利润分配方案公司对少数股东（除控股股东示例集团外的所有股东）每10股派送现金0.23元（含税）。向全体股东每10股派送2008年度现金红利0.78元（含税）。三、分红派息具体实施日期',('0.101','0','0')),
        ('two_leg_aggregate_cash_only','差异化分红送转：否。二、分配方案本公司全体A股股东。派发2016年度末期股息现金每股人民币0.460元（含税）；派发特别股息现金每股人民币2.510元（含税）。两项合计派发股息现金每股人民币2.970元（含税）。三、相关日期',('2.970','0','0')),
    ]


@pytest.mark.parametrize('mode,text,expected', fixtures())
def test_complete_source_scope_sets_gross_parameters_before_any_quote_comparison(mode,text,expected):
    p=historical_holder_plan(text,mode)
    assert (p['cash'],p['stock'],p['reserve'])==tuple(Decimal(v) for v in expected)
    assert p['source_scope'] and p['zero_leg_basis']


@pytest.mark.parametrize('index,old,new',[
    (0,'向全体股东','向控股股东'), (0,'二、权益分派日期','另派0.2元。二、权益分派日期'),
    (0,'实际每10股送10股','实际每10股送20股'), (0,'元人民币','股人民币'),
    (1,'1.20元','1.30元'), (1,'差异化分红送转：否','差异化分红送转：是'),
    (1,'三、相关日期','转增10股。三、相关日期'), (1,'全体A股股东','H股股东'),
    (2,'之外的全体股东','全部公司股东'), (2,'（含税）','（扣税后）'),
    (3,'本年度不进行资本公积转增股本','本年度进行资本公积转增股本'),
    (3,'1.5596元','1.5597元'),
    (4,'（含税）','（扣税后）'), (4,'二、股权登记日','转增10股。二、股权登记日'),
    (4,'本公司全体A股股东','公司H股股东'),
    (5,'3.241元','3.240元'), (5,'不参与上述分配','不承担其他义务'),
    (5,'三、股权登记日','送股10股。三、股权登记日'),
    (6,'外的所有股东','之外的某个股东'), (6,'0.101元','0.102元'),
    (6,'三、分红派息具体实施日期','转增10股。三、分红派息具体实施日期'),
    (7,'2.970元','2.960元'), (7,'差异化分红送转：否','差异化分红送转：是'),
])
def test_wrong_holder_scope_units_missing_legs_and_self_conflicting_components_remain_unproved(index,old,new):
    mode,text,_=fixtures()[index]
    with pytest.raises(ValueError):historical_holder_plan(text.replace(old,new),mode)
def test_cash_and_capital_stages_have_distinct_record_and_ex_dates():
    from decimal import Decimal
    from index_build.history_holder_plans import historical_holder_plan,sequential_cash_calendar
    text=('三、2006年度利润分配方案公司以资本公积转增股本前的总股本167597900股为基数，向全体股东每10股派送现金红利0.10元（含税），共计派发现金红利1675979.00元。'
          '资本公积转增股本后，按照派送现金红利股权登记日的总股本196747901股为基数，向全体股东每10股派送现金红利0.085184元（含税），共计派发现金红利1675979.00元。'
          '四、方案实施日期1、资本公积转增股本除权日：2007年7月5日。2、派送现金红利股权登记日：2007年7月6日。3、除息及现金红利发放日：2007年7月9日。五、分派对象')
    result=historical_holder_plan(text,'cash_after_separately_dated_capital_increase')
    assert result['cash']==Decimal('.0085184') and result['stock']==result['reserve']==0
    assert result['exact_cash']==Decimal('1675979')/Decimal('196747901')
    dates=sequential_cash_calendar(text)
    assert dates['fields']['ex_date']=='2007-07-09'
    assert dates['earlier_capital_ex_date']=='2007-07-05'
    import pytest
    for bad in [text.replace('0.085184元','0.085190元'),text.replace('向全体股东','向控股股东'),
                text.replace('1675979.00元。四','1675978.00元。四')]:
        with pytest.raises(ValueError):historical_holder_plan(bad,'cash_after_separately_dated_capital_increase')
    with pytest.raises(ValueError):sequential_cash_calendar(text.replace('2007年7月5日','2007年7月7日'))
