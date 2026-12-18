"""Optional reference budget: peak, uncached estimate in tenths of a microdollar."""
from pathlib import Path
import sqlite3
from contextlib import closing
from .view import compact

DB = Path(__file__).resolve().parents[1]/"runs/teacher/flash.sqlite"
LIMIT = 10_000_000


def transaction(path, fn):
    path.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, amount INTEGER, settled INTEGER)")
        result = fn(db)
        db.commit()
        return result


def spent(path=DB):
    return transaction(path, lambda db: db.execute("SELECT COALESCE(SUM(amount),0) FROM calls").fetchone()[0])


class Meter:
    def __init__(self, send, path=DB, limit=None):
        self.limit = limit
        self.send, self.path = send, path

    def __call__(self, body):
        reserve = (len(compact(body["messages"]).encode()) + 512)*3 + body["max_tokens"]*12
        def hold(db):
            total = db.execute("SELECT COALESCE(SUM(amount),0) FROM calls").fetchone()[0]
            if total + reserve > (LIMIT if self.limit is None else self.limit):
                raise RuntimeError("flash_limit")
            return db.execute("INSERT INTO calls(amount,settled) VALUES (?,0)",(reserve,)).lastrowid
        key = transaction(self.path, hold)
        result = self.send(body)
        usage = result.get("usage") or {}
        p, c, total = (usage.get(k) for k in ("prompt_tokens","completion_tokens","total_tokens"))
        if not all(type(x) is int and x >= 0 for x in (p,c,total)) or not p or total < p+c:
            raise RuntimeError("flash_usage")
        amount = 3*p + 12*(total-p)
        transaction(self.path, lambda db: db.execute("UPDATE calls SET amount=?,settled=1 WHERE id=?", (amount,key)))
        return result
