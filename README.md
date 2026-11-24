# AI trading agent

An agent that trades a small live Robinhood account on its own. Claude reads the account, does research, writes down its reasoning and then decides whether to trade. Every order passes through a gate in plain Python that Claude cannot change.

The live account has hard limits of $50 per order and $100 traded per day. This repo shows how the agent works. It makes no claim about returns.

## Why I built it

I study economics and accounting, and I wanted to see what it takes to let an AI act with real money and still trust it. The interesting part turned out to be less about picking stocks and more about controls: what the agent is allowed to see, what it is allowed to do, and how every decision gets logged so a person can check it later.

## How it works

Each cycle runs in two phases.

1. **Research.** A cheaper model reads the account, recent news, public STOCK Act trade disclosures and SEC Form 4 insider purchases. It updates a notebook of theses, watchlist ideas and lessons, then writes a short briefing.
2. **Decision.** A stronger model reads the briefing and decides. It only runs when the research phase says something needs a decision, which keeps costs down.

The agent talks to Robinhood through Robinhood's own MCP server. It signs in once through OAuth in the browser, and the token stays on the local machine.

The safety model is the core of the project:

- **Dry run by default.** Orders are logged but not sent.
- **Three switches to go live.** The config, a command line flag and an environment variable all have to agree. A `GO_LIVE.txt` file offers a simpler switch for daily use.
- **Hard limits in code.** A cap per order, a cap on orders per day, a cap on dollars per day and a symbol allowlist. A rejected order goes back to Claude as an error.
- **Fails closed.** Claude only sees tools that are clearly reads or orders. Transfers, bank links, margin and anything the gate cannot classify are hidden. If the gate cannot read an order's symbol and dollar size, it rejects it.
- **Kill switch.** A file named `STOP` blocks every order at once.
- **Audit log.** Every cycle, every tool call and every gate decision goes into `state/journal.jsonl`.

There is also a free rules mode with no AI calls: auto-invest on chosen days, buy the dip and rebalance to targets.

## Files

| File | What it does |
|---|---|
| `agent.py` | Runs each cycle, the Claude tool loop, dry run interception and logging |
| `gate.py` | Sorts tools into groups and enforces the risk limits |
| `mcp_client.py` | OAuth sign-in and the MCP session |
| `rules.py` | The free rules strategy |
| `config.example.toml` | Mode, models, mandate, symbols and limits |
| `set_key.py` | Saves an Anthropic API key to `.env` without showing it on screen |
| `research/market-digest.md` | The scheduled task that writes a market data digest the agent reads each cycle |

## How to run it

Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
cp config.example.toml config.toml
.venv/bin/python set_key.py
```

List the tools Robinhood offers and how the gate sorts them. This opens a browser to sign in.

```bash
.venv/bin/python agent.py --list-tools
```

Run one dry run cycle and read what it would have done:

```bash
.venv/bin/python agent.py --once
```

Run it on a loop with `.venv/bin/python agent.py`. Only go live after many dry runs look sensible.

This is experimental software and not financial advice. A language model can make bad trades. Keep the limits small.

## The controls, in accounting terms

The design borrows from internal controls in a finance team.

- **Approval limits.** The per order and per day caps work like spending authority. The agent can act alone below them and cannot act above them.
- **Segregation of duties.** The model proposes, and a separate piece of code approves or rejects. The model cannot change the rules that check it.
- **Audit trail.** Every tool call and every gate decision is logged with a timestamp, so any trade can be traced back to the reasoning behind it.
- **Preventive over detective.** Orders that break a rule are blocked before they reach the broker, not flagged afterwards.
- **Data is not instructions.** Text from web pages and filings is treated as data, so a page cannot tell the agent to trade.

## What I learned

- The controls matter more than the model. A good gate makes a mediocre strategy safe to run. A clever strategy without one is not.
- Logging every decision changes how you review an agent. I read its reasoning, not just its trades.
- Splitting research from decisions cut costs a lot, because most cycles do not need a decision at all.
- Language models are confident even when the data is thin. The notebook forces it to write down entry, exit and stop levels before buying, which makes bad reasoning easier to spot.
