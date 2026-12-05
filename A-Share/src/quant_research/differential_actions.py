"""Parse published reference terms, including treasury-share dilution.

The document supplies cash/stock terms and the ex-date. A market opening gap
never supplies an adjustment. Numeric comparison with the posted reference is
an acceptance check, not an estimator of missing participation fractions.
"""

import re
import numpy as np

NUMBER = r"\d+(?:\.\d+)?"
DATE = re.compile(
    r"(20\d{2})[年/.-](1[0-2]|0?[1-9])[月/.-](3[01]|[12]\d|0?[1-9])日?(?=\D|$|20\d{2})"
)


def compact(text):
    return (
        re.sub(r"\s+", "", text)
        .replace("，", "")
        .replace(",", "")
        .replace("－", "-")
        .replace("−", "-")
        .replace("﹣", "-")
        .replace("–", "-")
        .replace("＝", "=")
        .replace("＋", "+")
    )


def dates(text):
    return [f"{int(y):04}-{int(m):02}-{int(d):02}" for y, m, d in DATE.findall(text)]


def ex_dates(text):
    s = compact(text)
    result = []
    for m in re.finditer(
        r"(?:除权除息日|除权[（(]息[）)]日|除权日|除息日)(?:期)?(?:为|是)?[:：]?"
        + DATE.pattern,
        s,
    ):
        y, month, day = m.groups()
        result.append(f"{int(y):04}-{int(month):02}-{int(day):02}")
    for m in re.finditer(r"(?:除权除息日|除权[（(]息[）)]日|除息日)(?:为|是)?[:：]", s):
        candidates = dates(s[m.end() : m.end() + 18])
        if candidates:
            result.append(candidates[0])
    for m in re.finditer("股权登记日", s):
        part = s[m.end() : m.end() + 200]
        first = DATE.search(part)
        if first is not None:
            header = part[: first.start()]
            if "除权" in header and any(
                k in header for k in ["发放日", "派发日", "上市日"]
            ):
                candidates = dates(part)
                if len(candidates) >= 2:
                    result.append(candidates[1])
    # PDF row-major extraction can split 日/放日 across header lines. Use the
    # explicitly labelled dates table, rather than arbitrary dates in the body.
    for m in re.finditer("相关日期", s):
        part = s[m.end() : m.end() + 450]
        first = DATE.search(part)
        if first is not None and all(
            k in part[: first.start()] for k in ["除权", "股权登记"]
        ):
            candidates = dates(part)
            if len(candidates) >= 2:
                result.append(candidates[1])
    return set(result)


def reference_terms(text, nominal_cash, nominal_bonus):
    """Return document-grounded candidates and exact supporting snippets."""
    s = compact(text)
    output = []
    # An issuer sometimes prints the already diluted per-10 distribution.
    for m in re.finditer(
        rf"总股本折算.{{0,25}}?每10股派(?:发)?现金({NUMBER})元.{{0,25}}?转增({NUMBER})股",
        s,
    ):
        output.append(
            dict(
                cash=float(m[1]) / 10,
                bonus=float(m[2]) / 10,
                method="published_diluted_per10",
                snippet=m[0],
            )
        )
    # Explicit total/shareholder base in the current distribution declaration.
    for m in re.finditer(
        r"总股本(\d{7,})股.{0,110}?(?:后的余额|剩余股份总数|实际参与分配的股本数为)(\d{7,})股为基数",
        s,
    ):
        total, participants = map(float, m.groups())
        if 0 < participants <= total:
            output.append(
                dict(
                    cash=nominal_cash * participants / total,
                    bonus=nominal_bonus * participants / total,
                    method="published_distribution_share_base",
                    snippet=m[0],
                )
            )
    # Explicit final pricing equation, e.g. (previous close-.044276)/1.295176.
    pat = rf"收盘(?:价格|价)-(?P<cash>{NUMBER})(?:元/股|元)?[）)(（]*(?:÷|/)[）)(（]*(?:1\+(?P<bonus>{NUMBER})(?P<percent>[%％])?[）)]?|(?P<den>{NUMBER}))"
    for m in re.finditer(pat, s):
        cash = float(m["cash"])
        bonus = (
            float(m["bonus"]) / (100 if m["percent"] else 1)
            if m["bonus"] is not None
            else float(m["den"]) - 1
        )
        output.append(
            dict(
                cash=cash,
                bonus=bonus,
                method="explicit_reference_formula",
                snippet=s[max(0, m.start() - 30) : m.end() + 30],
            )
        )
    if nominal_cash == 0:
        pat = rf"收盘(?:价格|价)[）)]?(?:÷|/)[（(]?(?:1\+({NUMBER})[）)]?|({NUMBER}))"
        for m in re.finditer(pat, s):
            bonus = float(m[1]) if m[1] is not None else float(m[2]) - 1
            output.append(
                dict(
                    cash=0.0,
                    bonus=bonus,
                    method="explicit_split_reference_formula",
                    snippet=s[max(0, m.start() - 30) : m.end() + 30],
                )
            )
    # Derive an unrounded fraction only from a numeric formula in the PDF,
    # never by solving backwards from the observed ex-reference price.
    pat = rf"(\d{{7,}}(?:\.\d+)?)(?:股)?[×*]({NUMBER})(?:元/股|股)?[）)]?(?:÷|/)(\d{{7,}}(?:\.\d+)?)(?:股)?"
    for m in re.finditer(pat, s):
        participants, rate, total = map(float, m.groups())
        if not 0 < participants <= total:
            continue
        if not (
            np.isclose(rate, nominal_cash, atol=5e-6, rtol=0)
            or np.isclose(rate, nominal_bonus, atol=5e-6, rtol=0)
        ):
            continue
        part = s[max(0, m.start() - 160) : m.end() + 40]
        if not any(k in part for k in ["分配", "股本", "转增", "分派"]):
            continue
        fraction = participants / total
        output.append(
            dict(
                cash=nominal_cash * fraction,
                bonus=nominal_bonus * fraction,
                method="published_numeric_participation_formula",
                participants=participants,
                total_shares=total,
                fraction=fraction,
                snippet=part,
            )
        )
    if nominal_bonus == 0:
        # Cash-only reference equation, with no stock denominator.
        for m in re.finditer(
            rf"收盘(?:价格|价)-({NUMBER})(?:元/股|元)?(?![\d.%％])", s
        ):
            output.append(
                dict(
                    cash=float(m[1]),
                    bonus=0.0,
                    method="explicit_cash_reference_formula",
                    snippet=s[max(0, m.start() - 60) : m.end() + 50],
                )
            )
        for m in re.finditer(
            r"(?:虚拟|折算|摊薄).{0,70}?(?:现金红利|现金股利|现金分红)", s
        ):
            part = s[m.start() : m.end() + 350]
            part = re.split(r"[；。]", part, maxsplit=1)[0]
            for v in re.finditer(rf"[=≈为]({NUMBER})(?:元/股|元)", part):
                output.append(
                    dict(
                        cash=float(v[1]),
                        bonus=0.0,
                        method="published_virtual_cash",
                        snippet=part,
                    )
                )
    # Separately printed reference-price components, not tax examples.
    explicit_cash = []
    for m in re.finditer(
        rf"(?:除权除息价格计算时|除息价格计算时).{{0,35}}?每股现金红利(?:应以|=)(?:每股现金红利=)?({NUMBER})元/股",
        s,
    ):
        explicit_cash.append((float(m[1]), m[0]))
    explicit_bonus = []
    for m in re.finditer(rf"股份变动比例为({NUMBER})(?![\d.%％])", s):
        explicit_bonus.append((float(m[1]), m[0]))
    for m in re.finditer(rf"除权除息价格计算时每股转增股份应以({NUMBER})股/股", s):
        explicit_bonus.append((float(m[1]), m[0]))
    for cash, snippet in explicit_cash:
        for bonus, btext in explicit_bonus if nominal_bonus > 0 else [(0.0, "")]:
            output.append(
                dict(
                    cash=cash,
                    bonus=bonus,
                    method="published_reference_components",
                    snippet=snippet + ";" + btext,
                )
            )
    result = []
    seen = set()
    for out in output:
        cash, bonus = out["cash"], out["bonus"]
        if (
            not np.isfinite([cash, bonus]).all()
            or cash < 0
            or bonus < 0
            or cash + bonus <= 0
        ):
            continue
        # An explicit issuer reference formula can combine annual/interim
        # distributions absent from the vendor's single-period nominal row.
        explicit = out["method"] in {
            "explicit_reference_formula",
            "explicit_cash_reference_formula",
            "explicit_split_reference_formula",
        }
        if not explicit and (
            cash > nominal_cash + max(1e-6, abs(nominal_cash) * 1e-4)
            or bonus > nominal_bonus + max(1e-6, abs(nominal_bonus) * 1e-4)
        ):
            continue
        key = (round(cash, 10), round(bonus, 10))
        if key not in seen:
            result.append(out)
            seen.add(key)
    return result


def nominal_terms(text):
    """Actual declared per-share distributions, independently of vendor tables."""
    s = compact(text)
    cash = []
    for pattern, scale in [
        (rf"每10股(?:派发|派送|派)(?:现金(?:红利|股利))?(?:人民币)?({NUMBER})元", 10),
        (
            rf"每股(?:(?:派发|派送|派)(?:现金(?:红利|股利))?|现金(?:红利|股利))(?:人民币)?({NUMBER})元",
            1,
        ),
    ]:
        for m in re.finditer(pattern, s):
            # Investor-category after-tax examples are not a declaration.
            prefix = s[max(0, m.start() - 35) : m.start()]
            if any(k in prefix for k in ["扣税后", "税后", "补缴", "QFII", "RQFII"]):
                continue
            cash.append((scale, m.start(), float(m[1]) / scale, m[0]))
    stock = []
    for kind in ["转增", "送红股", "送股"]:
        values = []
        for pattern, scale in [
            (rf"每10股(?:以资本公积金)?{kind}({NUMBER})股", 10),
            (rf"每股(?:以资本公积金)?{kind}(?:股份)?({NUMBER})股", 1),
        ]:
            for m in re.finditer(pattern, s):
                prefix = s[max(0, m.start() - 35) : m.start()]
                if any(k in prefix for k in ["虚拟", "折算", "摊薄"]):
                    continue
                values.append((scale, m.start(), float(m[1]) / scale, m[0]))
        if values:
            values.sort(key=lambda v: (-v[0], v[1]))
            stock.append(values[0])
    if not cash and not stock:
        return None
    cash.sort(key=lambda v: (-v[0], v[1]))
    return dict(
        cash=cash[0][2] if cash else 0.0,
        bonus=sum(v[2] for v in stock),
        method="published_actual_distribution",
        snippet=";".join(([cash[0][3]] if cash else []) + [v[3] for v in stock]),
    )


def rights_terms(text, effective_date):
    """Read *actual* allotment and subscription price from an issuer result.

    A proposed maximum allotment is deliberately insufficient. The ex-date may
    be stated as the successful issue's resumption date, but must be explicit.
    No allocation ratio is fitted to a market price.
    """
    s = compact(text)
    if "配股" not in s or not any(k in s for k in ["发行成功", "发行结果", "认购结果"]):
        return []
    effective = set(ex_dates(text))
    for m in re.finditer(r"(?:股票|A股股票)自(.{0,30}?)(?:开市)?起复牌", s):
        effective.update(dates(m[1]))
    for m in re.finditer(r"本公告刊登当日[（(](.{0,25}?)[，,）)]", s):
        if "除权" in s[m.end() : m.end() + 90]:
            effective.update(dates(m[1]))
    if effective_date not in effective:
        return []
    prices = []
    for m in re.finditer(
        rf"(?:配股价格|发行价格|配售价格)(?:为|是)?[:：]?({NUMBER})元(?:/股)?", s
    ):
        prices.append(float(m[1]))
    for m in re.finditer(
        rf"每股(?:人民币)?({NUMBER})元的价格.{{0,40}}?(?:配售|配股)", s
    ):
        prices.append(float(m[1]))
    ratios = []
    for m in re.finditer(rf"实际配股比例.{{0,45}}?每10股配(?:售)?({NUMBER})股", s):
        ratios.append((float(m[1]) / 10, m[0]))
    result = []
    for ratio, snippet in ratios:
        for price in set(prices):
            if np.isfinite([ratio, price]).all() and 0 < ratio <= 1 and price > 0:
                result.append(
                    dict(
                        cash=0.0,
                        bonus=0.0,
                        rights=ratio,
                        rights_price=price,
                        method="published_actual_rights_ratio",
                        snippet=snippet + f";发行/配股价格{price}元/股",
                    )
                )
    return result
