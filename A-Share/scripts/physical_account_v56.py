"""Raw-price shared account; no synthetic reinvestment on reference changes."""

from math import isfinite

from direction_account_v51 import DirectionAccount, rounded
from quant_research.physical_entitlements import PhysicalEntitlements
from quant_research.rights_subscriptions import RightsSubscriptions


class PhysicalAccount(DirectionAccount):
    def __init__(self, settings, *, distributions, rights_issues=(), **kwargs):
        if kwargs.pop("approved_actions", None):
            raise ValueError(
                "A physical account must not apply reference-price share conversion"
            )
        super().__init__(settings, approved_actions={}, **kwargs)
        self.entitlements = PhysicalEntitlements(distributions)
        self.rights = RightsSubscriptions(rights_issues)

    def values(self, prices=None):
        long, short = super().values(prices)
        marks = self.prices if prices is None else {**self.prices, **prices}
        extra_long, extra_short = self.entitlements.stock_values(marks)
        return long + extra_long + self.rights.stock_value(marks), short + extra_short

    def free_cash(self, prices=None):
        # A receivable does not fund an order. A manufactured dividend payable
        # is reserved, so it cannot be spent before its payment date.
        return super().free_cash(prices) - self.entitlements.cash_obligations()

    def net_asset_value(self, marks=None):
        long, short = self.values(marks)
        return (
            self.cash
            + long
            - short
            + self.entitlements.cash_value()
            + self.rights.deposit_value()
        )

    def economic_positions(self):
        result = dict(self.positions)
        for eid, q in self.entitlements.stock_claims.items():
            sid = self.entitlements.events_by_id[eid].security_id
            result[sid] = result.get(sid, 0) + q
        for eid, q in self.rights.stock_claims.items():
            sid = self.rights.issues[eid].security_id
            result[sid] = result.get(sid, 0) + q
        return {sid: q for sid, q in result.items() if q}

    def execute(self, sid, code, kind, requested, reference, bar, *, signal, marks):
        pending = sum(
            q
            for eid, q in self.entitlements.stock_claims.items()
            if self.entitlements.events_by_id[eid].security_id == sid
        )
        pending += sum(
            q
            for eid, q in self.rights.stock_claims.items()
            if self.rights.issues[eid].security_id == sid
        )
        if (kind == "short_open" and pending > 0) or (
            kind == "long_buy" and pending < 0
        ):
            # Do not create an opposite borrowed leg against locked owned stock
            # (or spend new long cash before a borrowed bonus obligation settles).
            self.events.append(
                dict(
                    trade_date=self.day,
                    security_id=sid,
                    kind=kind,
                    requested=requested,
                    filled=0,
                    reason="opposite_locked_distribution_pending",
                )
            )
            return 0
        return super().execute(
            sid, code, kind, requested, reference, bar, signal=signal, marks=marks
        )

    def begin(self, day):
        super().begin(day)
        cash, _ = self.entitlements.begin(day, self.positions)
        self.cash = rounded(self.cash + cash)
        cash, _ = self.rights.begin(day, self.positions, max(0.0, self.free_cash()))
        self.cash = rounded(self.cash + cash)
        # New shares are delivered before the listing-date execution window.
        # Other inventory is yesterday's position and satisfies ordinary T+1.
        self.available = {sid: abs(q) for sid, q in self.positions.items()}

    def apply_action(self, sid, posted):
        raise RuntimeError(
            "Reference-price reinvestment is forbidden in a physical account"
        )

    def close(self, marks, closed=()):
        names = (
            set(self.positions)
            | self.entitlements.required_marks()
            | self.rights.required_marks()
        )
        for sid in names:
            q = self.positions.get(sid, 0)
            claim_q = sum(
                n
                for eid, n in self.entitlements.stock_claims.items()
                if self.entitlements.events_by_id[eid].security_id == sid
            )
            p = marks.get(sid, self.prices.get(sid))
            if sid in closed and q + claim_q >= 0:
                # Claims to dividend cash survive a stock delisting; only the
                # stock/stock-receivable valuation is marked to zero here.
                p = 0.0
            elif sid in closed and q + claim_q < 0:
                p = self.prices.get(sid, p)
            if p is None or not isfinite(p) or p < 0:
                raise ValueError("Missing raw equity mark")
            self.prices[sid] = float(p)
        self.cash = rounded(self.cash + self.entitlements.settle_eod())
        if self.cash < -0.001:
            raise ValueError("Cannot finance contractual distribution payment")
        long, short = self.values()
        nav = self.net_asset_value()
        if nav <= 0:
            raise ValueError("Insolvent physical account")
        ret = nav / self.previous_nav - 1
        self.previous_nav = nav
        self.previous_day = self.day
        self.previous_short_value = short
        # Credited but unlisted shares may qualify for a later distribution.
        # Cross-book qualification uses documented credit dates, not listing
        # dates. Unknown credit dates cannot be guessed in an overlapping event.
        ordinary_sids = {
            e.security_id for e in self.entitlements.by_record.get(self.day, ())
        }
        rights_sids = {e.security_id for e in self.rights.by_record.get(self.day, ())}

        def locked(claims, registry, sids, date_field):
            quantities = {}
            for eid, q in claims.items():
                e = registry[eid]
                if e.security_id not in sids:
                    continue
                credit = getattr(e, date_field)
                if credit is None:
                    raise ValueError(
                        "Overlapping ownership requires share credit date evidence"
                    )
                if credit <= self.day:
                    quantities[e.security_id] = quantities.get(e.security_id, 0) + q
            return quantities

        def augmented(base, *additions):
            result = dict(base)
            for addition in additions:
                for sid, q in addition.items():
                    result[sid] = result.get(sid, 0) + q
            return result

        rights_for_ordinary = locked(
            self.rights.stock_claims, self.rights.issues, ordinary_sids, "credit_date"
        )
        self.entitlements.capture_record(augmented(self.positions, rights_for_ordinary))
        ordinary_for_rights = locked(
            self.entitlements.stock_claims,
            self.entitlements.events_by_id,
            rights_sids,
            "stock_credit_date",
        )
        rights_for_rights = locked(
            self.rights.stock_claims, self.rights.issues, rights_sids, "credit_date"
        )
        self.rights.capture_record(
            augmented(self.positions, ordinary_for_rights, rights_for_rights)
        )
        return dict(
            trade_date=self.day,
            nav=nav,
            cash=self.cash,
            long_value=long,
            short_liability=short,
            distribution_receivable=self.entitlements.cash_value(),
            distribution_payable_reserved=self.entitlements.cash_obligations(),
            stock_receivable_value=self.entitlements.stock_values(self.prices)[0],
            stock_distribution_liability=self.entitlements.stock_values(self.prices)[1],
            rights_subscription_deposit=self.rights.deposit_value(),
            rights_stock_receivable_value=self.rights.stock_value(self.prices),
            restricted_proceeds=sum(self.restricted.values()),
            cash_margin=self.margin_ratio * short,
            free_cash=self.free_cash(),
            gross_exposure=(long + short) / nav,
            net_exposure=(long - short) / nav,
            long_weight=long / nav,
            short_weight=short / nav,
            borrow_fee=self.borrow_cost,
            return_=ret,
            holdings=len(self.positions),
            unresolved_closed_shorts=sum(
                q < 0 and sid in closed for sid, q in self.positions.items()
            ),
            accounting_basis="raw_price_actual_shareholder_entitlements",
            investor_dividend_tax="gross_before_investor_specific_tax",
        )
