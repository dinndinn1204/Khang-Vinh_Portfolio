"""Material planning: explode the build plan through the BOM, roll stock forward day by day, suggest what to buy.

  need(day)    = sum over models of planned bikes x qty per bike
  ending(day)  = ending(day - 1) + inbound(day) - need(day)
  safety stock = z x sqrt(lead time x sd(daily need)^2 + mean(daily need)^2 x sd(lead time)^2)
  buy          = what brings the lowest ending stock of the horizon back up to safety stock, rounded up to the MOQ
"""
import math

import numpy as np
import pandas as pd

Z = 1.645   # 95 % service level


def safety_stock(mean, sd, lead, lead_sd, z=Z):
    return z * math.sqrt(lead * sd ** 2 + mean ** 2 * lead_sd ** 2)


def plan_materials(plan, bom, mats, inbound):
    days = sorted(plan["day"].unique())
    need = (plan.merge(bom, on="model").assign(q=lambda d: d["planned_bikes"] * d["qty_per_bike"])
            .pivot_table(index="material", columns="day", values="q", aggfunc="sum").reindex(columns=days).fillna(0))
    come = inbound.pivot_table(index="material", columns="day" if "day" in inbound else "eta", values="qty", aggfunc="sum")
    come = come.reindex(index=need.index, columns=days).fillna(0)
    m = mats.set_index("material").loc[need.index]
    ending = (come - need).cumsum(axis=1).add(m["on_hand"], axis=0)
    ss = [math.ceil(safety_stock(n.mean(), n.std(ddof=0), r.lead_time_days, r.lead_time_sd)) for (_, n), r in zip(need.iterrows(), m.itertuples())]
    out = m.assign(need=need.sum(axis=1).astype(int), inbound=come.sum(axis=1).astype(int), safety_stock=ss, lowest=ending.min(axis=1).astype(int))
    gap = (out["safety_stock"] - out["lowest"]).clip(lower=0)
    out["buy_qty"] = (np.ceil(gap / out["moq"]) * out["moq"]).astype(int)
    out["short_day"] = [next((i + 1 for i, v in enumerate(row) if v < 0), None) for row in ending.values]
    out["status"] = np.select([out["lowest"] < 0, out["buy_qty"] > 0], ["Runs out", "Below safety stock"], "Covered")
    # an order placed today lands after the lead time: too late if the stock runs out before that
    out["expedite"] = [d is not None and not pd.isna(d) and d <= lt for d, lt in zip(out["short_day"], out["lead_time_days"])]
    return out.reset_index(), ending


def self_check():
    plan = pd.DataFrame({"day": ["d1", "d2", "d3"], "model": "A", "planned_bikes": [10, 10, 10]})
    bom = pd.DataFrame({"model": ["A"], "material": ["X"], "qty_per_bike": [2]})
    mats = pd.DataFrame([("X", 45, 2, 0.0, 10)], columns=["material", "on_hand", "lead_time_days", "lead_time_sd", "moq"])
    out, end = plan_materials(plan, bom, mats, pd.DataFrame([("X", "d3", 5)], columns=["material", "eta", "qty"]))
    r = out.iloc[0]
    assert end.loc["X"].tolist() == [25, 5, -10], "stock rolls forward with inbound on its day"
    assert (r["short_day"], r["safety_stock"], r["buy_qty"], r["status"]) == (3, 0, 10, "Runs out")
    assert not r["expedite"], "2-day lead time beats a day-3 shortage"
    assert abs(safety_stock(10, 2, 4, 1, 1) - math.sqrt(116)) < 1e-9


if __name__ == "__main__":
    self_check()
    print("planning self-check OK")
