"""Dated issuer events and conservative, explicitly reconstructed calendar rows."""

import re
import unicodedata

import numpy as np
import pandas as pd


def explicit_stock_dates(text, event):
    if event not in {'停牌', '复牌'}:
        raise ValueError('Unsupported stock event')
    compact=re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
    date=r'(\d{4})年(\d{1,2})月(\d{1,2})日'
    suffix=r'(?:\(星期[一二三四五六日天]\))?(?:开市时?|开盘)?(?:之?日起?|起)?'+event
    found=set()
    for match in re.finditer(date+suffix,compact):
        prefix=compact[max(0,match.start()-180):match.start()]
        immediate=re.split(r'[。；，,]',prefix)[-1]
        if '预计' in immediate or '可能' in immediate:continue
        if '股票' not in immediate and not re.search(r'股票[^。；]{0,150}[。；]?[^。；]{0,100}$',prefix):continue
        # A second clause may omit its already explicit stock subject, e.g.
        # 股票于4月30日停牌，并于5月6日复牌. Bond-only dates are excluded.
        if '股票' not in immediate and any(v in immediate for v in ['债券','转债','权证']):continue
        y,m,d=match.groups();found.add(f'{int(y):04}-{int(m):02}-{int(d):02}')
    return sorted(found)


def apply_historical_status(frame, sessions, halt_days, normal_scope):
    """Preserve reported fields; calendar-only rows contain no fabricated quotes."""
    f = frame.copy()
    if 'source_original_row' in f or 'reported_is_st' in f:
        raise ValueError('Status reconstruction already applied')
    if f.trade_date.max() >= pd.Timestamp('2025-01-01'):
        raise ValueError('Reserved market observations forbidden')
    f['source_original_row'] = True
    f['reported_is_st'] = f.is_st
    f['status_provenance'] = np.where(f.is_st.notna(), 'source_reported', 'unresolved')
    f['halt_evidence_id'] = None
    keys = pd.MultiIndex.from_frame(f[['security_id', 'trade_date']])
    halt_days = halt_days.copy()
    halt_days['trade_date'] = pd.to_datetime(halt_days.trade_date)
    hk = pd.MultiIndex.from_frame(halt_days[['security_id', 'trade_date']])
    if hk.duplicated().any() or hk.isin(keys).any():
        raise ValueError('Halt ledger duplicates an existing source row')
    if not halt_days.evidence_verified.eq(True).all():
        raise ValueError('Unproved halt day')
    added = []
    bounds = f.groupby('security_id').trade_date.agg(['min', 'max'])
    identities = set(map(tuple, f[['security_id', 'instrument_id']].drop_duplicates().to_numpy()))
    for row in halt_days.itertuples(index=False):
        if (row.security_id, row.instrument_id) not in identities:
            raise ValueError('Halt ledger issuer identity mismatch')
        if row.security_id not in bounds.index or not bounds.loc[row.security_id, 'min'] < row.trade_date < bounds.loc[row.security_id, 'max']:
            raise ValueError('Halt ledger outside native internal coverage')
        session = sessions.get_indexer([row.trade_date])[0]
        if session < 0 or session + 1 >= len(sessions):
            raise ValueError('Invalid halt session')
        added.append(dict(security_id=row.security_id, instrument_id=row.instrument_id,
            exchange=row.instrument_id[:2], trade_date=row.trade_date, available_date=sessions[session + 1],
            session_id=session, canonical_security_day=True, observed_trade=False, trade_status=0,
            source_original_row=False, is_st=np.nan, reported_is_st=np.nan,
            status_provenance='unresolved', halt_evidence_id=row.evidence_id,
            action_evidence='verified_halt_notice'))
    if added:
        f = pd.concat([f, pd.DataFrame(added)], ignore_index=True)
    if normal_scope.get('classification') != 'retrospectively_reconstructed_normal' or normal_scope.get('first_warning_effective') != '2025-05-06':
        raise ValueError('Unverified normal-status scope')
    if normal_scope.get('start') != '2021-11-15' or normal_scope.get('end_exclusive') != '2025-01-01':
        raise ValueError('Normal-status reconstruction must remain inside audited BSE history')
    mask = (f.exchange.eq('bj') & f.is_st.isna() & f.trade_date.ge(pd.Timestamp(normal_scope['start']))
            & f.trade_date.lt(pd.Timestamp(normal_scope['end_exclusive'])))
    f.loc[mask, 'is_st'] = 0
    f.loc[mask, 'status_provenance'] = 'retrospectively_reconstructed_normal'
    return f.sort_values(['security_id', 'session_id']).reset_index(drop=True)
