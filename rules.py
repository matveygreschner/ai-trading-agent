"""Rule-based strategy: no AI calls, so it costs nothing to run.

Three rule types, all configured in config.toml under [rules]:
  auto_invest - buy a fixed dollar amount on chosen weekdays
  buy_the_dip - buy a fixed dollar amount when a symbol falls X% below its previous close
  rebalance   - trade back to target percentages when a holding drifts too far

Every order is previewed with Robinhood's simulator, then passes through the same gate (limits,
dry run, kill switch) as the Claude agent's orders. Each rule fires at most once per day.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mcp_client import result_to_text

ET = ZoneInfo("America/New_York")
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def is_crypto(symbol: str) -> bool:
    return symbol.upper().endswith("-USD")


def stock_market_open(now: datetime) -> bool:
    """Regular US session, weekdays 9:30-16:00 ET. (Exchange holidays aren't detected; Robinhood
    queues or rejects those orders, and the rule tries again next cycle.)"""
    t = now.astimezone(ET)
    return t.weekday() < 5 and (t.hour, t.minute) >= (9, 30) and t.hour < 16


def next_market_open(now: datetime) -> datetime:
    """Next weekday 9:30 ET after `now` (exchange holidays aren't detected)."""
    from datetime import timedelta
    t = now.astimezone(ET)
    candidate = t.replace(hour=9, minute=30, second=0, microsecond=0)
    if candidate <= t:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


async def call(session, name: str, args: dict) -> tuple[dict, str | None]:
    """Call a read tool and return (data, error)."""
    text, is_error = result_to_text(await session.call_tool(name, args))
    if is_error:
        return {}, text[:500]
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}, f"unexpected response from {name}: {text[:200]}"
    return parsed.get("data", parsed), None


class RulesEngine:
    def __init__(self, cfg: dict, mode: str, state_dir: Path, log):
        self.rules = cfg.get("rules", {})
        self.max_order_usd = cfg["risk"]["max_order_usd"]
        self.mode = mode
        self.log = log
        self.state_file = state_dir / f"rules_state_{mode}.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}

    def _fired_today(self, key: str, today: str) -> bool:
        return self.state.get(key) == today

    def _mark(self, key: str, today: str):
        self.state[key] = today
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self.state, indent=2))

    # ---- market data ---------------------------------------------------------------------------
    async def snapshot(self, session, symbols: set[str]) -> dict:
        data, err = await call(session, "get_accounts", {})
        if err:
            raise RuntimeError(f"get_accounts failed: {err}")
        acct = next((a for a in data.get("accounts", []) if a.get("agentic_allowed")), None)
        if not acct:
            raise RuntimeError("Robinhood reports no account this agent can trade.")
        an, rhs = acct["account_number"], acct["rhs_account_number"]

        port, err = await call(session, "get_portfolio", {"account_number": an})
        if err:
            raise RuntimeError(f"get_portfolio failed: {err}")
        snap = {
            "account_number": an, "rhs_account_number": rhs,
            "total_value": float(port.get("total_value") or 0),
            "cash": float(port.get("cash") or 0),
            "buying_power": float((port.get("buying_power") or {}).get("buying_power") or 0),
            "crypto_buying_power": float((port.get("crypto_buying_power") or {}).get("buying_power") or 0),
            "qty": {}, "price": {}, "prev_close": {},
        }

        eq, _ = await call(session, "get_equity_positions", {"account_number": an})
        for p in eq.get("positions", []):
            snap["qty"][p["symbol"].upper()] = float(p.get("shares_available_for_sells") or p.get("quantity") or 0)
        cr, _ = await call(session, "get_crypto_positions", {"rhs_account_number": rhs})
        for p in cr.get("results", []):
            code = (p.get("currency") or {}).get("code") or p.get("asset_code") or p.get("symbol", "")
            code = code.upper().replace("-USD", "")
            if code:
                snap["qty"][f"{code}-USD"] = float(p.get("quantity_transferable") or p.get("quantity") or 0)

        stocks = sorted(s for s in symbols if not is_crypto(s))
        cryptos = sorted(s for s in symbols if is_crypto(s))
        if stocks:
            q, err = await call(session, "get_equity_quotes", {"symbols": stocks})
            if err:
                self.log(f"Stock quotes failed: {err}")
            for r in q.get("results", []):
                quote = r.get("quote") or {}
                sym = quote.get("symbol", "").upper()
                price = float(quote.get("last_trade_price") or 0)
                if quote.get("venue_last_non_reg_trade_time", "") > quote.get("venue_last_trade_time", ""):
                    price = float(quote.get("last_non_reg_trade_price") or price)
                snap["price"][sym] = price
                snap["prev_close"][sym] = float(quote.get("adjusted_previous_close") or 0)
        if cryptos:
            q, err = await call(session, "get_crypto_quotes", {"symbols": cryptos, "rhs_account_number": rhs})
            if err:
                self.log(f"Crypto quotes failed: {err}")
            for r in q.get("results", []):
                base = r.get("symbol", "").upper().removesuffix("USD").rstrip("-")
                sym = f"{base}-USD"
                snap["price"][sym] = float(r.get("mark_price") or 0)
                snap["prev_close"][sym] = float(r.get("open_price") or 0)
        return snap

    # ---- rule evaluation -----------------------------------------------------------------------
    def wanted_symbols(self) -> set[str]:
        syms = {r["symbol"].upper() for r in self.rules.get("auto_invest", [])}
        syms |= {r["symbol"].upper() for r in self.rules.get("buy_the_dip", [])}
        syms |= {s.upper() for s in (self.rules.get("rebalance") or {}).get("targets", {})}
        return syms

    def proposals(self, snap: dict, now: datetime) -> list[dict]:
        """Return orders the rules want right now: {key, symbol, side, amount, reason}."""
        today = now.astimezone(ET).date().isoformat()
        weekday = DAYS[now.astimezone(ET).weekday()]
        out = []

        def tradable_now(sym):
            return is_crypto(sym) or stock_market_open(now)

        for i, r in enumerate(self.rules.get("auto_invest", [])):
            sym, key = r["symbol"].upper(), f"auto_invest:{i}:{r['symbol'].upper()}"
            days = [d.lower()[:3] for d in r.get("days", ["mon"])]
            if ("daily" in days or weekday in days) and not self._fired_today(key, today) and tradable_now(sym):
                out.append({"key": key, "symbol": sym, "side": "buy", "amount": float(r["amount_usd"]),
                            "reason": f"auto-invest ${r['amount_usd']} on {', '.join(days)}"})

        for i, r in enumerate(self.rules.get("buy_the_dip", [])):
            sym, key = r["symbol"].upper(), f"buy_the_dip:{i}:{r['symbol'].upper()}"
            price, prev = snap["price"].get(sym, 0), snap["prev_close"].get(sym, 0)
            if not price or not prev or self._fired_today(key, today) or not tradable_now(sym):
                continue
            change = (price - prev) / prev * 100
            if change <= -abs(float(r["drop_pct"])):
                out.append({"key": key, "symbol": sym, "side": "buy", "amount": float(r["amount_usd"]),
                            "reason": f"{sym} is down {change:.1f}% vs previous close (trigger -{abs(r['drop_pct'])}%)"})

        rb = self.rules.get("rebalance") or {}
        targets = {s.upper(): float(p) for s, p in rb.get("targets", {}).items()}
        if rb.get("enabled") and targets and snap["total_value"] > 0:
            total = snap["total_value"]
            for sym, target_pct in targets.items():
                key = f"rebalance:{sym}"
                price = snap["price"].get(sym, 0)
                if not price or not tradable_now(sym) or self._fired_today(key, today):
                    continue
                value = snap["qty"].get(sym, 0) * price
                actual_pct = value / total * 100
                if abs(actual_pct - target_pct) < float(rb.get("drift_pct", 5)):
                    continue
                diff = target_pct / 100 * total - value
                # Move in steps no bigger than the per-order cap; later days continue the rebalance.
                step = min(abs(diff), float(self.max_order_usd))
                out.append({"key": key, "symbol": sym, "side": "buy" if diff > 0 else "sell",
                            "amount": round(step, 2),
                            "reason": f"rebalance {sym}: {actual_pct:.1f}% of account vs target "
                                      f"{target_pct:.0f}% (step ${step:.2f} of ${abs(diff):.2f})"})
        return out

    # ---- order building ------------------------------------------------------------------------
    @staticmethod
    def order_call(p: dict, snap: dict) -> tuple[str, str, dict]:
        """Return (review_tool, place_tool, args) for a proposal."""
        amount = f"{p['amount']:.2f}"
        if is_crypto(p["symbol"]):
            args = {"rhs_account_number": snap["rhs_account_number"], "symbol": p["symbol"],
                    "side": p["side"], "type": "market", "dollar_amount": amount}
            return "preview_crypto_order", "place_crypto_order", args
        args = {"account_number": snap["account_number"], "symbol": p["symbol"], "side": p["side"],
                "type": "market", "dollar_amount": amount, "time_in_force": "gfd",
                "market_hours": "regular_hours"}
        return "review_equity_order", "place_equity_order", args


async def run_rules_cycle(session, engine: RulesEngine, handle_tool, journal, log):
    """One cycle: snapshot the account, evaluate rules, preview and place what they want."""
    now = datetime.now().astimezone()
    snap = await engine.snapshot(session, engine.wanted_symbols())
    log(f"Account ${snap['total_value']:.2f} (cash ${snap['cash']:.2f}); "
        f"prices: {', '.join(f'{s} {p:,.2f}' for s, p in sorted(snap['price'].items()))}")
    proposals = engine.proposals(snap, now)
    if not proposals:
        log("No rule wants to trade right now.")
    calls, results = [], []
    today = now.astimezone(ET).date().isoformat()
    for p in proposals:
        review_tool, place_tool, args = engine.order_call(p, snap)
        log(f"Rule: {p['reason']} -> {p['side']} ${p['amount']:.2f} {p['symbol']}")
        text, is_error = result_to_text(await session.call_tool(review_tool, args))
        calls.append({"tool": review_tool, "args": args, "outcome": "error" if is_error else "ok",
                      "result": text[:1500]})
        if is_error:
            log(f"  Robinhood's preview rejected it: {text[:300]}")
            results.append(f"{p['reason']}: preview rejected")
            continue
        text, is_error = await handle_tool(place_tool, {**args, "ref_id": str(uuid.uuid4())}, session,
                                           calls, over_budget=False)
        if not is_error:
            engine._mark(p["key"], today)
        results.append(f"{p['reason']}: {'error: ' if is_error else ''}{text[:200]}")
    summary = "; ".join(results) or "No rule triggered."
    log(f"Summary: {summary}")
    journal({"type": "cycle", "strategy": "rules", "mode": engine.mode, "summary": summary, "calls": calls})
