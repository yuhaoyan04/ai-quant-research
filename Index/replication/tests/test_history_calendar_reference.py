from decimal import Decimal
from index_build.history_calendar_reference import calendar_reference_parameter_sets,parameter_set_reference_ticks


def test_rounding_disagreement_is_preserved_and_not_selected_by_market_quote():
    rows=[dict(source_kind='cninfo',leg_id='annual',plan='10派2.99999元',cash='.3'),
          dict(source_kind='baostock',cash='.3',stock='0',reserve='0')]
    parameters=calendar_reference_parameter_sets(rows)
    assert {v[0] for v in parameters}=={Decimal('.3'),Decimal('.299999')}
    assert parameter_set_reference_ticks('3.15',parameters)==['2.85']
    assert len(parameter_set_reference_ticks('3.1449995',parameters))==2


def test_two_legs_are_added_once_and_a_partial_annual_record_is_not_an_extra_leg():
    rows=[dict(source_kind='cninfo',leg_id='annual',plan='10派0.21元'),
          dict(source_kind='cninfo',leg_id='special',plan='10派0.41元')]
    rows += [dict(source_kind='baostock',cash='.062',stock='0',reserve='0'),
             dict(source_kind='sina',cash='.021',stock='0',reserve='0')]
    parameters=calendar_reference_parameter_sets(rows)
    assert parameters==[(Decimal('.062'),Decimal(0),Decimal(0))]
    assert parameter_set_reference_ticks('12.11',parameters)==['12.05']
