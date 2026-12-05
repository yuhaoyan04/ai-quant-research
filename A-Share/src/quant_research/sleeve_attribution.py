"""Self-financing attribution of a shared net account to target sleeves.

Internal ownership transfers occur at the execution-clock mark. They generate
neither a market order nor PnL. Actual residual inventory is kept, including
failed exits. Sleeve cash can be negative: funding is shared at account level.
"""
import numpy as np


def allocate_integer(total, weights):
    if total == 0:
        return np.zeros(len(weights), dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("Invalid allocation weights")
    desired = abs(total)*w/w.sum()
    out = np.floor(desired).astype(np.int64)
    left = abs(total)-int(out.sum())
    order = np.argsort(-(desired-out), kind="stable")
    out[order[:left]] += 1
    return out*(1 if total>0 else -1)


class SleeveAttribution:
    def __init__(self, capital, count=5):
        self.cash = np.full(count, capital/count, dtype=float)
        self.inventory = [{} for _ in range(count)]
        self.previous_nav = self.cash.copy()
        self.count = count

    def apply_actions(self, actions):
        for a in actions:
            sid = a["security_id"]
            old = np.array([abs(s.get(sid,0)) for s in self.inventory])
            if not old.sum():
                raise ValueError("Action inventory attribution missing")
            q = allocate_integer(a["new_shares"],old)
            self.cash += a["cash_delta"]*old/old.sum()
            for i,s in enumerate(self.inventory):
                if q[i]:
                    s[sid] = int(q[i])
                else:
                    s.pop(sid,None)

    def reconcile(self, positions, targets, transfer_marks, actual_cash):
        names = set(positions) | {s for p in self.inventory for s in p}
        for sid in sorted(names):
            old = np.array([s.get(sid,0) for s in self.inventory],dtype=np.int64)
            total = positions.get(sid,0)
            w = np.array([max(0,(1 if total>0 else -1)*t.get(sid,0)) for t in targets],dtype=float)
            if not w.sum():
                w = np.abs(old).astype(float)
            if not w.sum():
                w = np.ones(self.count)
            new = allocate_integer(total,w)
            price = transfer_marks.get(sid)
            if price is None or not np.isfinite(price) or price<0:
                raise ValueError("Missing internal transfer mark")
            self.cash -= (new-old)*price
            for i,s in enumerate(self.inventory):
                if new[i]:
                    s[sid] = int(new[i])
                else:
                    s.pop(sid,None)
        # Shared execution costs, borrowing, and funding residual are allocated
        # equally, explicitly. This does not change total PnL or actual fills.
        self.cash += (actual_cash-self.cash.sum())/self.count
        assert abs(self.cash.sum()-actual_cash)<1e-5

    def close(self, marks, actual_nav):
        value = np.array([sum(q*marks[sid] for sid,q in s.items()) for s in self.inventory])
        nav = self.cash+value
        if abs(nav.sum()-actual_nav)>1e-4:
            raise ValueError("Sleeve NAV does not sum to the real account")
        pnl = nav-self.previous_nav
        contribution = pnl/self.previous_nav.sum()
        self.previous_nav = nav
        return [dict(sleeve=i,cash=self.cash[i],stock_value=value[i],nav=nav[i],pnl=pnl[i],return_contribution=contribution[i]) for i in range(self.count)]
