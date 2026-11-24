"""Save your Anthropic API key into .env without showing it on screen."""
import getpass
import os
import re
from pathlib import Path

env = Path(__file__).resolve().parent / ".env"
key = getpass.getpass("Paste your Anthropic API key, then press Enter (it stays hidden): ")
key = "".join(key.split())  # drop stray spaces or line breaks from the paste
match = re.search(r"sk-ant-[A-Za-z0-9_\-]+", key)
if not match:
    raise SystemExit("That doesn't look like an Anthropic key (they start with sk-ant-). Nothing was saved.")
key = match.group(0)

lines = env.read_text().splitlines() if env.exists() else []
lines = [l for l in lines if not l.startswith("ANTHROPIC_API_KEY=")]
lines.insert(0, f"ANTHROPIC_API_KEY={key}")
env.write_text("\n".join(lines) + "\n")
os.chmod(env, 0o600)
print(f"Saved. Key ends in ...{key[-4:]}")
