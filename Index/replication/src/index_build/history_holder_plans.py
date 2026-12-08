"""Read complete, explicitly scoped historical distribution schemes.

The returned terms describe the named holder class. They are not company-wide
capital dilution ratios, tax-adjusted payouts, or proof of actual settlement.
"""
import re
import unicodedata
from decimal import Decimal


def normalized(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).replace(',', '').replace('，', '')


def unique_decimal(matches):
    values = {Decimal(v) for v in matches}
    if len(values) != 1:
        raise ValueError('No unique source-declared allocation')
    return next(iter(values))


def historical_holder_plan(text, mode):
    s = normalized(text)
    number = r'(\d+(?:\.\d+)?)'
    if mode=='cash_after_separately_dated_capital_increase':
        blocks=re.findall(r'三、20\d{2}年度利润分配方案(.*?)四、方案实施日期',s)
        if len(blocks)!=1:raise ValueError('Missing complete sequential cash distribution section')
        plan=blocks[0]
        if any(v in plan for v in ['送股','送红股','配股','每10股转增']):raise ValueError('Cash section contains another stock allocation')
        schemes=re.findall(r'总股本'+number+r'股为基数向全体股东每10股派送现金红利'+number+r'元\(含税\)',plan)
        if len(schemes)!=2 or '资本公积转增股本前' not in plan or '资本公积转增股本后' not in plan:
            raise ValueError('Both pre-capital and post-capital cash bases must be explicit')
        gross=re.findall(r'共计派发现金红利'+number+r'元',plan)
        if len(gross)!=2 or Decimal(gross[0])!=Decimal(gross[1]):raise ValueError('Cash amount changed between capital stages')
        old_cap,old_per_ten=map(Decimal,schemes[0]);new_cap,new_per_ten=map(Decimal,schemes[1])
        if old_cap*old_per_ten/10!=Decimal(gross[0]) or new_cap<=old_cap:
            raise ValueError('Sequential gross cash or capital basis differs')
        exact_per_ten=Decimal(gross[0])/new_cap*10
        quantum=Decimal(1).scaleb(new_per_ten.as_tuple().exponent)
        if not new_per_ten<=exact_per_ten<new_per_ten+quantum:
            raise ValueError('Displayed later cash is incompatible with its aggregate and share basis')
        # The explicit displayed per-ten term is rounded. Preserve the exact
        # aggregate/new-capital term for the pricing caller as well.
        return dict(cash=new_per_ten/10,exact_cash=Decimal(gross[0])/new_cap,stock=Decimal(0),reserve=Decimal(0),
            scope='all_registered_holders_at_later_cash_stage_after_separate_capital_event',source_scope=plan,
            zero_leg_basis='whole_later_cash_only_stage_with_separate_earlier_capital_dates')
    if mode=='asset_sale_and_annual_public_cash':
        blocks=re.findall(r'二、利润分配方案(.*?)三、股权登记日',s)
        if len(blocks)!=1:raise ValueError('Missing whole asset-sale and annual scheme')
        plan=blocks[0]
        if any(v in plan for v in ['送股','送红股','转增','配股']) or '不参与上述分配' not in plan:
            raise ValueError('Unsupported share leg or missing excluded new-controller scope')
        legs=re.findall(r'每10股派送现金红利'+number+r'元\(含税\)',plan)
        actual=re.findall(r'对于居民企业股东\(不含QFII\)其现金红利所得税自行缴纳实际派送现金红利为每10股人民币'+number+r'元',s)
        if len(legs)!=2 or len(actual)!=1 or sum(map(Decimal,legs))!=Decimal(actual[0]):
            raise ValueError('Two distinct cash legs do not match the literal gross public-holder aggregate')
        return dict(cash=Decimal(actual[0])/10,stock=Decimal(0),reserve=Decimal(0),
            scope='public_holders_eligible_for_both_asset_sale_and_annual_cash',source_scope=plan,
            zero_leg_basis='whole_two_cash_leg_scheme_and_explicit_gross_public_holder_aggregate')
    if mode=='transitional_and_annual_public_cash':
        blocks=re.findall(r'二、20\d{2}年度利润分配方案(.*?)三、分红派息具体实施日期',s)
        if len(blocks)!=1:raise ValueError('Missing complete transitional/annual cash scheme')
        plan=blocks[0]
        if any(v in plan for v in ['送股','送红股','转增','配股']):raise ValueError('Not a whole cash-only scheme')
        transitional=re.findall(r'公司对少数股东\(除控股股东[^)]{1,60}外的所有股东\)每10股派送现金'+number+r'元\(含税\)',plan)
        annual=re.findall(r'向全体股东每10股派送20\d{2}年度现金红利'+number+r'元\(含税\)',plan)
        actual=re.findall(r'向除[^。;；]{1,50}外的其他股东每股派发现金红利'+number+r'元\(含税\)',s)
        if len(transitional)!=1 or len(annual)!=1 or len(actual)!=1 or (Decimal(transitional[0])+Decimal(annual[0]))/10!=Decimal(actual[0]):
            raise ValueError('Distinct transitional/annual legs and literal eligible-holder aggregate disagree')
        return dict(cash=Decimal(actual[0]),stock=Decimal(0),reserve=Decimal(0),
            scope='registered_holders_excluding_controller_eligible_for_transitional_and_annual_cash',source_scope=plan,
            zero_leg_basis='complete_transitional_plus_annual_cash_only_scheme_and_literal_public_aggregate')
    if mode == 'declared_aggregate_interim_and_special_cash_only':
        blocks=re.findall(r'一、股息具体派发方案(.*?)二、股权登记日',s)
        if len(blocks)!=1:raise ValueError('Missing whole interim/special cash scheme')
        plan=blocks[0]
        if any(v in plan for v in ['送股','送红股','转增','配股']):raise ValueError('Not a complete cash-only scheme')
        values=re.findall(r'向全体股东每股派发中期现金红利及特别股息总计'+number+r'元人民币\(含税\)',plan)
        if len(values)!=1 or '本公司全体A股股东' not in s:raise ValueError('Combined gross cash and A-share scope not proved')
        return dict(cash=Decimal(values[0]),stock=Decimal(0),reserve=Decimal(0),
            scope='all_registered_A_share_holders',source_scope=plan,
            zero_leg_basis='complete_declared_aggregate_interim_and_special_cash_scheme')
    if mode == 'closed_per_ten_stock_cash':
        blocks = re.findall(r'一、权益分派方案(.*?)二、权益分派日期', s)
        if len(blocks) != 1:
            raise ValueError('Missing unique complete distribution section')
        plan = blocks[0]
        if any(k in plan for k in ['转增', '另送', '另派', '另有', '另行分配', '其中', '配股', '美元', '港元']):
            raise ValueError('Unsupported additional share leg in the full scheme')
        gross = re.findall(r'向全体股东每10股送' + number + r'股派' + number + r'元人民币\(含税', plan)
        if len(gross) != 1:
            raise ValueError('Incomplete ordinary per-ten stock and gross-cash scheme')
        stock, cash = [Decimal(v)/10 for v in gross[0]]
        # If tax prose repeats the stock leg, it must describe the same shares.
        tax_stock = {Decimal(v)/10 for v in re.findall(r'实际每10股送' + number + '股', plan)}
        if tax_stock and tax_stock != {stock}:
            raise ValueError('Tax paragraph introduces another share allocation')
        return dict(cash=cash, stock=stock, reserve=Decimal(0),
                    scope='all_registered_original_holders', source_scope=plan,
                    zero_leg_basis='complete_closed_per_ten_scheme_without_additional_share_leg')
    if mode == 'two_leg_aggregate_cash_only':
        blocks = re.findall(r'二、分配方案(.*?)三、相关日期', s)
        if len(blocks) != 1 or '差异化分红送转:否' not in s:
            raise ValueError('Missing complete non-differential scheme')
        plan = blocks[0]
        if any(k in plan for k in ['送股', '送红股', '转增', '配股', '不参与', '另行分配']):
            raise ValueError('A complete cash-only scheme is required')
        annual = re.findall(r'每股派发现金红利人民币' + number + r'元\(含税\)', plan)+re.findall(r'派发20\d{2}年度末期股息现金每股人民币'+number+r'元\(含税\)',plan)
        special = re.findall(r'每股派发现金人民币' + number + r'元\(含税\)', plan)+re.findall(r'派发特别股息现金每股人民币'+number+r'元\(含税\)',plan)
        totals = re.findall(r'两项合计派发现金红利' + number + r'元\(含税\)', plan)+re.findall(r'两项合计派发股息现金每股人民币'+number+r'元\(含税\)',plan)
        if len(annual) != 1 or len(special) != 1 or len(totals) != 1:
            raise ValueError('Both distinct legs and the explicit aggregate must be present')
        cash = Decimal(annual[0]) + Decimal(special[0])
        if cash != Decimal(totals[0]) or '全体A股股东' not in plan:
            raise ValueError('Cash components or eligible A-share holder scope disagree')
        return dict(cash=cash, stock=Decimal(0), reserve=Decimal(0),
                    scope='all_registered_A_share_holders', source_scope=plan,
                    zero_leg_basis='complete_nondifferential_cash_only_scheme_two_explicit_legs')
    if mode == 'explicit_public_holder_cash_reserve_summary':
        pattern = (r'综上所述[^。]{0,80}本公司除控股股东[^。]{1,60}之外的全体股东有权享有每10股派发现金红利'
                   + number + r'元\(含税\)转增' + number + r'股。')
        summaries = list(re.finditer(pattern, s))
        if len(summaries) != 1:
            raise ValueError('Missing unique complete cash/reserve summary for public holders')
        cash, reserve = [Decimal(v)/10 for v in summaries[0].groups()]
        return dict(cash=cash, stock=Decimal(0), reserve=reserve,
                    scope='registered_public_holders_excluding_controlling_shareholder',
                    source_scope=summaries[0][0],
                    zero_leg_basis='complete_scoped_cash_and_reserve_summary_no_additional_share_leg')
    if mode == 'explicit_public_holder_cash_compensation':
        blocks = re.findall(r'一、分红派息方案(.*?)二、保荐意见', s)
        if len(blocks) != 1:
            raise ValueError('Missing entire cash compensation plan and sponsor boundary')
        plan = blocks[0]
        if ('本年度不进行资本公积转增股本' not in plan or
            any(k in plan for k in ['送股', '送红股', '配股', '另行分配']) or
            '转增' in plan.replace('本年度不进行资本公积转增股本','')):
            raise ValueError('Cash-only/no-stock scope not proved')
        one = re.findall(r'无限售条件流通股股东实际每股可派发现金红利' + number + r'元\(含税\)', s)
        ten = re.findall(r'每10股实际可派发现金股利' + number + r'元\(含税\)', plan)
        cash = unique_decimal(one)
        if not ten or {Decimal(v)/10 for v in ten} != {cash}:
            raise ValueError('Per-share and per-ten actual public-holder cash disagree')
        if not re.search(r'现金分红[^。]{0,50}补偿无限售条件流通股股东', plan):
            raise ValueError('Additional public-holder cash compensation is not explicit')
        return dict(cash=cash, stock=Decimal(0), reserve=Decimal(0),
                    scope='unrestricted_public_holders_excluding_compensating_controller',
                    source_scope=plan, zero_leg_basis='complete_cash_compensation_plan_no_stock_allocation')
    raise ValueError('Unknown historical holder scheme grammar')


def sequential_cash_calendar(text):
    """Read cash roles only within the explicit multi-stage implementation list."""
    from datetime import date
    s=normalized(text)
    blocks=re.findall(r'四、方案实施日期(.*?)五、',s)
    if len(blocks)!=1:raise ValueError('No complete multi-stage implementation date section')
    day=r'(20\d{2})年(\d{1,2})月(\d{1,2})日'
    def one(pattern):
        matches=re.findall(pattern+day,blocks[0])
        if len(matches)!=1:raise ValueError('No unique typed sequential implementation date')
        return date(*map(int,matches[0])).isoformat()
    capital=one(r'资本公积转增股本除权日[:：]')
    registration=one(r'派送现金红利股权登记日[:：]')
    cash=one(r'除息及现金红利发放日[:：]')
    if not capital<registration<cash:raise ValueError('Capital and cash stages are not chronological')
    return dict(fields=dict(ex_date=cash,registration_date=registration,cash_payment_date=cash),
        earlier_capital_ex_date=capital,calendar_selected_without_native_date_or_price=True)
