# AI trading agent

An agent that trades a small live Robinhood account. It reads the account, does research, writes down its reasoning and decides whether to trade. Every order passes through a gate in plain Python that the model cannot change.

Hard limits on the live account: $50 per order and $100 per day. No claim about returns.

## How it works

1. **Research.** A cheaper model reads the account, news, STOCK Act disclosures and SEC Form 4 insider buys, updates a notebook and writes a briefing.
2. **Decision.** A stronger model reads the briefing and decides. It only runs when research says a decision is needed.

It connects through Robinhood's MCP server, signing in once with OAuth.

## Controls

- Dry run by default. Going live needs the config, a flag and an environment variable to agree.
- Caps per order, orders per day and dollars per day, plus a symbol allowlist.
- Fails closed: transfers, bank links, margin and anything unclassified are hidden.
- A file named `STOP` blocks every order.
- Every cycle, tool call and gate decision is logged to `state/journal.jsonl`.

There is also a rules mode with no model calls: scheduled buys, buy the dip and rebalancing.

## Files

| File | What it does |
|---|---|
| `agent.py` | Runs each cycle and the tool loop |
| `gate.py` | Sorts tools and enforces the limits |
| `mcp_client.py` | Sign-in and the MCP session |
| `rules.py` | The rules mode |
| `config.example.toml` | Mode, models, symbols and limits |
| `set_key.py` | Saves the API key to `.env` without showing it |

## Run it

Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
cp config.example.toml config.toml
.venv/bin/python set_key.py
.venv/bin/python agent.py --list-tools   # sign in and see how tools are sorted
.venv/bin/python agent.py --once         # one dry run cycle
```

Run `agent.py` with no flag to loop. Only go live after many sensible dry runs.

Experimental software, not financial advice. Keep the limits small.
