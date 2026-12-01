"""Read public source snapshots and the upstream A-share data."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pytdx.reader.gbbq_reader import GbbqReader

CSI = 'https://www.csindex.com.cn/csindex-home/perf/index-perf'
CNI = 'https://www.cnindex.com.cn/market/market/getIndexDailyDataWithDataFormat'
TDX = 'https://www.tdx.com.cn/products/data/data/dbf/gbbq.zip'
BENCHMARK_CODES = {'000300': 'H00300', '000905': 'H00905', '000852': 'H00852', '399006': '399606'}
MARKET_COLUMNS = [
    'instrument_id', 'security_id', 'trade_date', 'available_date', 'exchange', 'close', 'pre_close',
    'amount', 'float_shares_est', 'trade_status', 'observed_trade', 'is_st', 'qfq_return_1d',
    'return_reference_consistent',
]


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def fetch(cache, filename, url):
    path = cache / filename
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        request = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urlopen(request, timeout=90) as response, TemporaryDirectory(dir=cache) as temp:
            staged = Path(temp) / filename
            staged.write_bytes(response.read())
            staged.replace(path)
    return path


def load_benchmarks(cache, start, end, indices=BENCHMARK_CODES):
    series, sources = {}, {}
    for price in indices:
        total = BENCHMARK_CODES[price]
        for code in (price, total):
            is_cni = price == '399006'
            if is_cni:
                url = f'{CNI}?indexCode={code}&startDate={start:%Y-%m-%d}&endDate={end:%Y-%m-%d}&frequency=day'
            else:
                url = f'{CSI}?indexCode={code}&startDate={start:%Y%m%d}&endDate={end:%Y%m%d}'
            path = fetch(cache, f'{code}.json', url)
            payload = json.loads(path.read_bytes())
            if str(payload.get('code')) != '200' or not payload.get('data'):
                raise ValueError(f'Invalid benchmark response for {code}: {path}')
            data = payload['data']
            if is_cni:
                if data['indexCode'] != code:
                    raise ValueError(f'Unexpected index identity in {path}')
                rows = pd.DataFrame(data['data'], columns=data['item']).rename(columns={'timestamp': 'date'})
            else:
                rows = pd.DataFrame(data).rename(columns={'tradeDate': 'date'})
                if set(rows['indexCode']) != {code}:
                    raise ValueError(f'Unexpected index identity in {path}')
            rows['date'] = pd.to_datetime(rows['date'], format='%Y-%m-%d' if is_cni else '%Y%m%d')
            rows['close'] = pd.to_numeric(rows['close'])
            rows = rows.loc[rows['date'].between(start, end)]
            if rows.empty or not np.isfinite(rows['close']).all() or not rows['close'].gt(0).all():
                raise ValueError(f'Missing or invalid index levels in {path}')
            series[code] = rows.set_index('date', verify_integrity=True)['close'].sort_index()
            sources[code] = {'endpoint': CNI if is_cni else CSI, 'file': path.name, 'sha256': digest(path)}
    return series, sources


def capital_archive(cache):
    archive = fetch(cache, 'gbbq.zip', TDX)
    archive_hash = digest(archive)
    parsed = cache / f'gbbq-{archive_hash[:16]}.parquet'
    if not parsed.is_file():
        with ZipFile(archive) as package, TemporaryDirectory(dir=cache) as temp:
            raw = Path(temp) / 'gbbq'
            raw.write_bytes(package.read('gbbq'))
            records = GbbqReader().get_df(raw)
            staged = Path(temp) / parsed.name
            records.to_parquet(staged, index=False)
            staged.replace(parsed)
    return pd.read_parquet(parsed), {'url': TDX, 'sha256': archive_hash, 'file': archive.name}


def load_market(root, first_year, end):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    if manifest['version'] != 'daily_qfq_v1':
        raise ValueError(f'Unexpected upstream version in {manifest_path}')
    annual = []
    for year in range(first_year, end.year + 1):
        relative = f'daily/year={year}/data.parquet'
        if relative not in manifest['partitions']:
            raise ValueError(f'Missing upstream partition for {year}')
        frame = pd.read_parquet(root / relative, columns=MARKET_COLUMNS, filters=[
            ('canonical_security_day', '=', True), ('trade_date', '<=', end.date()),
        ])
        annual.append(frame)
    market = pd.concat(annual, ignore_index=True)
    for column in ('trade_date', 'available_date'):
        market[column] = pd.to_datetime(market[column])
    if market.duplicated(['security_id', 'trade_date']).any():
        raise ValueError('Duplicate canonical stock dates')
    linked = market['qfq_return_1d'].notna()
    recorded = market.loc[linked, 'qfq_return_1d']
    implied = market.loc[linked, 'close'] / market.loc[linked, 'pre_close'] - 1
    if not np.allclose(recorded, implied, rtol=0, atol=1e-12):
        raise ValueError('Upstream adjusted returns disagree with the ex-rights references')
    return market.sort_values(['trade_date', 'security_id'], ignore_index=True), digest(manifest_path)
