"""Durable admission control for paid optimizer requests (amounts in USD nanodollars).

Reservations survive processes/restarts. Unknown server charges are never released
automatically. This controls this application's admitted work, not the provider's
invoice, taxes, other clients, or changes to the recorded pricing assumptions.
"""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
import json
import sqlite3
import uuid
import warnings

MAX_EXPERIMENT_USD = 10
DEFAULT_ARM_CAPS = {'A': 0, 'B': 2.5, 'C': 2.5, 'D': 5}
PAID_PRICES = {
    # USD nanodollars/token: input, cache write, output. Standard processing.
    'gpt-6.1-sol': (2000, 2500, 10000),
    'gpt-6-sol': (2000, 2500, 10000),
    'gpt-6-luna': (100, 125, 500),
}


class BudgetStop(BaseException):
    """Control-flow stop, deliberately outside Exception-based model retry handlers."""


def money(value) -> int:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError('Expected finite nonnegative USD amount')
    return int((amount * 1_000_000_000).to_integral_value(rounding=ROUND_CEILING))


def sol_cost(input_tokens: int, output_tokens: int, *, cache_write_tokens: int = 0) -> int:
    """Standard Sol pricing; cache reads conservatively charged as ordinary input."""
    return model_cost('gpt-6.1-sol', input_tokens, output_tokens, cache_write_tokens=cache_write_tokens)


def model_cost(model: str, input_tokens: int, output_tokens: int, *, cache_write_tokens: int = 0) -> int:
    if model not in PAID_PRICES:
        raise ValueError('No approved pricing policy for this paid model')
    if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens, cache_write_tokens)):
        raise ValueError('Invalid token counts')
    if cache_write_tokens > input_tokens:
        raise ValueError('Cache writes exceed input usage')
    long = input_tokens > 272_000
    inp, write, out = PAID_PRICES[model]
    return ((input_tokens * inp + cache_write_tokens * (write - inp)) * (2 if long else 1)
            + output_tokens * (out * 3 // 2 if long else out))


class BudgetLedger:
    def __init__(self, path: Path, *, experiment_id: str, total_usd=10,
                 arm_caps=None, alert_usd=8):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = {'experiment_id': experiment_id, 'total': money(total_usd),
                         'arms': {k: money(v) for k, v in (DEFAULT_ARM_CAPS if arm_caps is None else arm_caps).items()},
                         'alert': money(alert_usd), 'currency': 'USD', 'version': 1}
        if not experiment_id or not 0 < self.settings['total'] <= money(MAX_EXPERIMENT_USD) or self.settings['alert'] > self.settings['total']:
            raise ValueError('Invalid budget settings')
        with self._transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, arm TEXT NOT NULL, role TEXT NOT NULL, state TEXT NOT NULL, reserved INTEGER NOT NULL, charged INTEGER, metadata TEXT NOT NULL, usage TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS flags (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
            old = db.execute('SELECT payload FROM settings WHERE id=1').fetchone()
            if old is None:
                db.execute('INSERT INTO settings VALUES (1,?)', (json.dumps(self.settings, sort_keys=True),))
            elif json.loads(old[0]) != self.settings:
                raise ValueError('Existing ledger settings differ; never reset or silently raise the budget')

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _used(db, arm=None):
        where, args = (' WHERE arm=?', (arm,)) if arm else ('', ())
        return db.execute('SELECT COALESCE(SUM(CASE WHEN state="settled" THEN charged ELSE reserved END),0) FROM requests' + where, args).fetchone()[0]

    def reserve(self, arm: str, role: str, amount: int, metadata: dict) -> str:
        if arm not in self.settings['arms'] or role not in {'analyst', 'reflection'}:
            raise ValueError('Unknown paid arm or role')
        if type(amount) is not int or amount <= 0:
            raise ValueError('A positive request reservation is required')
        with self._transaction() as db:
            current = json.loads(db.execute('SELECT payload FROM settings WHERE id=1').fetchone()[0])
            if current != self.settings:
                raise BudgetStop('Budget settings changed; reopen the ledger before any paid call')
            halt = db.execute('SELECT value FROM flags WHERE name="halted"').fetchone()
            if halt:
                raise BudgetStop(f'Paid calls halted: {halt[0]}')
            used = self._used(db)
            if used + amount > self.settings['total'] or self._used(db, arm) + amount > self.settings['arms'][arm]:
                raise BudgetStop(f'Insufficient reserved budget for arm {arm}; no request sent')
            identifier = uuid.uuid4().hex
            db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)',
                       (identifier, arm, role, 'reserved', amount, None, json.dumps(metadata, sort_keys=True), None))
            if used + amount >= self.settings['alert'] and not db.execute('SELECT 1 FROM flags WHERE name="alerted"').fetchone():
                db.execute('INSERT INTO flags VALUES ("alerted","true")')
                warnings.warn('Optimizer budget alert: accounted spend plus reservations reached the alert threshold', stacklevel=2)
        return identifier

    @classmethod
    def tighten_existing(cls, path: Path, *, expected_experiment_id: str,
                         experiment_id: str, total_usd=10, arm_caps=None, alert_usd=8):
        """Explicit offline migration; preserve every request, charge and halt flag.

        Never creates a missing ledger or raises any existing allowance. A crash
        between ledger/spec updates fails closed because their identities differ.
        """
        path = Path(path)
        if not path.is_file():
            raise ValueError('Cannot migrate a missing ledger')
        new = {'experiment_id': experiment_id, 'total': money(total_usd),
               'arms': {k: money(v) for k, v in (DEFAULT_ARM_CAPS if arm_caps is None else arm_caps).items()},
               'alert': money(alert_usd), 'currency': 'USD', 'version': 1}
        if not experiment_id or not 0 < new['total'] <= money(MAX_EXPERIMENT_USD) or new['alert'] > new['total']:
            raise ValueError('Invalid tightened budget')
        instance = cls.__new__(cls)
        instance.path = path
        with instance._transaction() as db:
            old = json.loads(db.execute('SELECT payload FROM settings WHERE id=1').fetchone()[0])
            if old['experiment_id'] != expected_experiment_id:
                raise ValueError('Existing experiment identity differs')
            if (new['total'] > old['total'] or new['alert'] > old['alert']
                    or set(new['arms']) != set(old['arms'])
                    or any(v > old['arms'][k] for k, v in new['arms'].items())):
                raise ValueError('Migration may only lower budget limits')
            if db.execute('SELECT COUNT(*) FROM requests WHERE state=?', ('reserved',)).fetchone()[0]:
                raise ValueError('Cannot change budgets while requests are pending')
            db.execute('UPDATE settings SET payload=? WHERE id=1', (json.dumps(new, sort_keys=True),))
        return cls(path, experiment_id=experiment_id, total_usd=total_usd,
                   arm_caps=arm_caps, alert_usd=alert_usd)

    def unknown(self, identifier: str, reason: str):
        with self._transaction() as db:
            row = db.execute('SELECT state FROM requests WHERE id=?', (identifier,)).fetchone()
            if row is None or row[0] != 'reserved':
                raise ValueError('Only a pending request can have an unknown charge')
            db.execute('UPDATE requests SET state="unknown" WHERE id=?', (identifier,))
            db.execute('INSERT OR REPLACE INTO flags VALUES ("halted",?)', ('unresolved request charge: ' + reason,))

    def settle(self, identifier: str, amount: int, usage: dict):
        if type(amount) is not int or amount < 0:
            raise ValueError('Invalid settlement')
        breached = False
        with self._transaction() as db:
            row = db.execute('SELECT state,reserved,arm FROM requests WHERE id=?', (identifier,)).fetchone()
            if row is None or row[0] != 'reserved':
                raise ValueError('Only a pending request may be settled automatically')
            db.execute('UPDATE requests SET state="settled",charged=?,usage=? WHERE id=?',
                       (amount, json.dumps(usage, sort_keys=True), identifier))
            breached = amount > row[1] or self._used(db) > self.settings['total'] or self._used(db, row[2]) > self.settings['arms'][row[2]]
            if breached:
                db.execute('INSERT OR REPLACE INTO flags VALUES ("halted","reservation bound exceeded; reconcile before continuing")')
        if breached:
            raise BudgetStop('Usage exceeded the reserved bound; recorded charge and stopped further paid calls')

    def snapshot(self):
        with self._transaction() as db:
            used = self._used(db)
            return {'settings': self.settings, 'accounted_usd': used / 1e9,
                    'remaining_usd': max(0, self.settings['total'] - used) / 1e9,
                    'arms_usd': {a: self._used(db, a) / 1e9 for a in self.settings['arms']},
                    'states': dict(db.execute('SELECT state,COUNT(*) FROM requests GROUP BY state')),
                    'flags': dict(db.execute('SELECT name,value FROM flags'))}
