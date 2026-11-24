"""Decides which Robinhood MCP tools Claude may see, and enforces hard limits on the ones that act.

Tool classes:
  READ    - runs freely (includes Robinhood's order simulators, which never place anything)
  ORDER   - trades with real money: checked against every [risk] limit
  ACTION  - changes your account but moves no money (alerts, watchlists, scans): counted per day
  BLOCKED - never shown to Claude

Fail-closed: in dry_run nothing in ORDER or ACTION is sent; in live, an order whose symbol or dollar
size the gate can't determine is rejected.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

READ, ORDER, ACTION, BLOCKED = "read", "order", "action", "blocked"

_NEVER = re.compile(r"transfer|withdraw|deposit|bank|wire|password|setting|recurring|margin|"
                    r"journal|disable|link|exercise", re.I)
_ORDER = re.compile(r"order|buy|sell|trade", re.I)
_CANCEL = re.compile(r"cancel", re.I)
_READ_VERB = re.compile(r"^(get|list|search|fetch|read|lookup|find|view|show|describe)[_-]", re.I)
_READ_NOUN = re.compile(r"quote|price|portfolio|position|holding|balance|account|history|market|"
                        r"instrument", re.I)
_WRITE_VERB = re.compile(r"create|update|set|place|submit|post|modify|replace", re.I)


def classify(tool, cfg: dict) -> str:
    name = tool.name
    if name in cfg.get("blocked_tools", []):
        return BLOCKED
    if name in cfg.get("order_tools", []):
        return ORDER
    if name in cfg.get("action_tools", []):
        return ACTION
    if name in cfg.get("read_tools", []):
        return READ
    if cfg.get("only_listed_tools"):
        return BLOCKED
    # Heuristic fallback, only used when only_listed_tools = false.
    ann = getattr(tool, "annotations", None)
    read_only = bool(ann and getattr(ann, "read_only_hint", None))
    if _NEVER.search(name):
        return BLOCKED
    if _READ_VERB.search(name) and not _WRITE_VERB.search(name):
        return READ
    if _CANCEL.search(name) or _ORDER.search(name):
        return ORDER  # order-like names always go through the gate, even if marked read-only
    if read_only or (_READ_NOUN.search(name) and not _WRITE_VERB.search(name)):
        return READ
    return BLOCKED


def _find(args: dict, keys: list[str]):
    lower = {k.lower(): v for k, v in args.items()}
    for k in keys:
        if k.lower() in lower and lower[k.lower()] not in (None, ""):
            return lower[k.lower()]
    for v in args.values():  # one level of nesting, e.g. {"order": {...}}
        if isinstance(v, dict):
            found = _find(v, keys)
            if found is not None:
                return found
    return None


def _num(v) -> float:
    return float(str(v).replace("$", "").replace(",", "").strip())


def _norm(sym: str) -> str:
    """BTC, BTC-USD and BTCUSD all compare equal; stock tickers are unchanged."""
    s = str(sym).upper().strip()
    return s[:-4] if s.endswith("-USD") else s


def option_ids(args: dict) -> list[str]:
    return [leg.get("option_id") for leg in (args.get("legs") or []) if isinstance(leg, dict)]


def parse_instruments(text: str) -> dict[str, dict]:
    """Map option_id -> instrument info from a get_option_instruments result."""
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    out = {}

    def walk(o):
        if isinstance(o, dict):
            if "id" in o and "chain_symbol" in o:
                out[o["id"]] = o
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(data)
    return out


@dataclass
class Gate:
    mode: str                      # "dry_run" or "live"
    limits: dict
    symbols: set[str]
    arg_keys: dict
    state_file: Path
    allow_any_stock: bool = False  # stocks/ETFs (and options on them) skip the symbol list
    protected: set[str] = field(default_factory=set)  # the user's own holdings; never traded
    state: dict = field(default_factory=dict)

    def __post_init__(self):
        self.symbols = {_norm(s) for s in self.symbols}
        self.protected = {_norm(s) for s in self.protected}
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self._roll_day()

    def _roll_day(self):
        today = date.today().isoformat()
        if self.state.get("day") != today:
            self.state = {"day": today, "orders": 0, "notional": 0.0, "actions": 0}
        self.state.setdefault("actions", 0)

    def _save(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self.state, indent=2))

    def _allowed_symbol(self, sym, stock: bool = False) -> bool:
        if _norm(sym) in self.protected:
            return False
        if stock and self.allow_any_stock:
            return True
        n = _norm(sym)
        return n in self.symbols or (n.endswith("USD") and n[:-3] in self.symbols)

    # ---- account actions (alerts, watchlists, scans) ----------------------------------------
    def check_action(self, stop_file: Path) -> tuple[bool, str]:
        self._roll_day()
        if stop_file.exists():
            return False, f"kill switch active ({stop_file.name} exists)"
        if self.state["actions"] >= self.limits["max_account_actions_per_day"]:
            return False, "daily limit for account actions (alerts, watchlists, scans) reached"
        return True, "within limits"

    def record_action(self):
        self.state["actions"] += 1
        self._save()

    # ---- orders ------------------------------------------------------------------------------
    def check(self, tool_name: str, args: dict, stop_file: Path,
              instruments: dict[str, dict] | None = None) -> tuple[bool, str, float]:
        """Return (allowed, reason, notional_usd)."""
        self._roll_day()
        if stop_file.exists():
            return False, f"kill switch active ({stop_file.name} exists); no orders allowed", 0
        if _CANCEL.search(tool_name):
            return True, "cancel request", 0
        if self.state["orders"] >= self.limits["max_orders_per_day"]:
            return False, "daily order limit reached; no more orders today", 0

        if "option" in tool_name:
            ok, reason, notional = self._check_option(args, instruments or {})
        elif "advanced" in tool_name:
            ok, reason, notional = self._check_advanced(args)
        else:
            ok, reason, notional = self._check_simple(args, stock="crypto" not in tool_name)
        if not ok:
            return False, reason, 0

        if notional <= 0:
            return False, "order amount must be positive", 0
        special = self._symbol_limit(tool_name, args)
        max_order = special["max_order_usd"] if special else self.limits["max_order_usd"]
        if notional > max_order:
            return False, f"${notional:.2f} exceeds max_order_usd (${max_order:.2f})", 0
        if self.is_sell(tool_name, args):
            # Selling stock or crypto already owned only reduces risk, so it doesn't use up
            # (or get blocked by) the daily dollar limit. Short selling isn't possible here:
            # the account is cash-only and option selling is gated separately.
            return True, "within limits (sale of an existing holding)", notional
        if special:
            # This symbol has its own daily buy allowance, kept apart from the general one.
            sym = _norm(_find(args, self.arg_keys["symbol"]))
            used = self.state.get("symbol_notional", {}).get(sym, 0.0)
            if used + notional > special["max_daily_usd"]:
                left = special["max_daily_usd"] - used
                return False, f"would exceed the {sym} daily limit (${left:.2f} left today)", 0
            return True, f"within the {sym}-only limits", notional
        if self.state["notional"] + notional > self.limits["max_daily_notional_usd"]:
            left = self.limits["max_daily_notional_usd"] - self.state["notional"]
            return False, f"would exceed max_daily_notional_usd (${left:.2f} left today)", 0
        return True, "within limits", notional

    def _check_simple(self, args: dict, stock: bool):
        """Stock and crypto orders."""
        sym = _find(args, self.arg_keys["symbol"])
        if sym is None:
            return False, "could not find the symbol in the order arguments", 0
        if not self._allowed_symbol(sym, stock):
            return False, f"{sym} is not on the allowed symbol list", 0
        otype = str(_find(args, self.arg_keys["order_type"]) or "").lower()
        allowed = self.limits["allowed_order_types"]
        if otype not in allowed:
            return False, f"order type {otype!r} not allowed (allowed: {', '.join(allowed)})", 0
        notional = _find(args, self.arg_keys["amount_usd"])
        if notional is None:
            qty = _find(args, self.arg_keys["quantity"])
            price = _find(args, self.arg_keys["price"])
            if qty is None or price is None:
                return False, ("order size must be given as dollar_amount, or as quantity with a "
                               "limit_price, so the agent's limits can be checked"), 0
            notional = _num(qty) * _num(price)
        return True, "", _num(notional)

    def _check_option(self, args: dict, instruments: dict[str, dict]):
        if not self.limits.get("allow_options"):
            return False, "options trading is turned off (allow_options = false)", 0
        legs = [l for l in (args.get("legs") or []) if isinstance(l, dict)]
        if not legs:
            return False, "option order has no legs", 0
        if str(args.get("type") or "limit").lower() != "limit":
            return False, "option orders must be limit orders, so the premium is known up front", 0
        multiplier = 0.0
        for leg in legs:
            info = instruments.get(leg.get("option_id"))
            if not info:
                return False, f"could not look up option contract {leg.get('option_id')}", 0
            if not self._allowed_symbol(info.get("chain_symbol", ""), stock=True):
                return False, f"options on {info.get('chain_symbol')} are not on the allowed symbol list", 0
            multiplier = max(multiplier, _num(info.get("trade_value_multiplier") or 100))
        opens_short = any(str(l.get("position_effect")).lower() == "open" and
                          str(l.get("side")).lower() == "sell" for l in legs)
        if opens_short and not self.limits.get("allow_option_selling"):
            if len(legs) == 1 or str(args.get("direction")).lower() != "debit":
                return False, ("opening a short option position (selling to open, or a credit "
                               "spread) is turned off (allow_option_selling = false)"), 0
        qty, price = args.get("quantity"), args.get("price")
        if qty is None or price is None:
            return False, "option orders need quantity and price", 0
        return True, "", _num(qty) * _num(price) * multiplier

    def _check_advanced(self, args: dict):
        """OCO bracket: take-profit limit + stop-loss on an existing position."""
        sym = args.get("symbol")
        if not sym or not self._allowed_symbol(sym, stock=True):
            return False, f"{sym} is not on the allowed symbol list", 0
        try:
            qty = _num(args["quantity"])
            tp = _num(args["take_profit_limit_price"])
            sl = _num(args["stop_loss_stop_price"])
        except (KeyError, TypeError, ValueError):
            return False, "OCO orders need quantity, take_profit_limit_price and stop_loss_stop_price", 0
        return True, "", qty * max(tp, sl)

    def _symbol_limit(self, tool_name: str, args: dict) -> dict | None:
        """Per-symbol limits from [risk.symbol_limits] (plain stock orders only)."""
        if "option" in tool_name or "advanced" in tool_name or "crypto" in tool_name:
            return None
        sym = _find(args, self.arg_keys["symbol"])
        table = {_norm(k): v for k, v in (self.limits.get("symbol_limits") or {}).items()}
        return table.get(_norm(sym)) if sym is not None else None

    def order_symbol(self, tool_name: str, args: dict) -> str | None:
        """The symbol to book a buy under, if it has its own limits; else None."""
        if self._symbol_limit(tool_name, args) is None:
            return None
        return _norm(_find(args, self.arg_keys["symbol"]))

    def is_sell(self, tool_name: str, args: dict) -> bool:
        """A plain stock or crypto sell order (not options, not OCO brackets)."""
        if "option" in tool_name or "advanced" in tool_name or _CANCEL.search(tool_name):
            return False
        return str(_find(args, ["side"]) or "").lower() == "sell"

    def record(self, notional: float, sell: bool = False, symbol: str | None = None):
        if notional <= 0:  # cancels don't count toward the daily order limit
            return
        self.state["orders"] += 1
        if sell:  # sales of existing holdings don't use up the daily dollar limit
            pass
        elif symbol:  # buys of a symbol with its own limits use its own allowance
            per = self.state.setdefault("symbol_notional", {})
            per[symbol] = per.get(symbol, 0.0) + notional
        else:
            self.state["notional"] += notional
        self._save()
