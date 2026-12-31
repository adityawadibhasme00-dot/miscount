"""Check each total in a query: was a row counted twice, or left out?"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal

from sqlglot import exp

from .load import Problem, quote
from .trace import (Rid, Scope, Tracer, Unknown, aggregates, flat, group_keys, has_subtotals, join_labels, own,
                    plain, totals, value_parts)

UNAFFECTED = (exp.Min, exp.Max, exp.AnyValue)  # repeating a row does not change these


def distinct_list(inner) -> bool:
    """COLLECT_SET, ARRAY_AGG(DISTINCT ...) and friends: each value appears once."""
    if isinstance(inner, (exp.ArrayUniqueAgg, exp.ApproxDistinct)):
        return True
    if not isinstance(inner, (exp.ArrayAgg, exp.GroupConcat)):
        return False
    node = inner.this
    if isinstance(node, exp.Order):  # ARRAY_AGG(DISTINCT x ORDER BY x)
        node = node.this
    return isinstance(node, exp.Distinct)


@dataclass
class Finding:
    kind: str      # "twice", "overlap", "merged", "blank", "left_out", "empty" or "note"
    text: str
    amount: float | None = None


@dataclass
class Result:
    total: str                 # the total as written, such as SUM(o.total)
    where: str                 # the WITH block or subquery it is in, or ""
    value: float | None = None
    status: str = "ok"         # "ok", "look", "info" or "unknown"
    reason: str = ""           # why the status is "unknown"
    findings: list = field(default_factory=list)
    once: float | None = None  # the value if every row counted once
    repeated_for: tuple | None = None  # ("orders", "payments"): orders rows repeat for each payments row

    def kinds(self) -> set:
        return {f.kind for f in self.findings if f.kind != "note"}

    def add(self, kind, text, amount=None):
        self.findings.append(Finding(kind, text, amount))
        if kind != "note" and self.status != "unknown":
            self.status = "look"


@dataclass
class Item:
    """One piece of an aggregate: in SUM(a - b), a and b are checked separately."""
    value: str          # SQL for the value of one row
    ids: tuple          # every identity the value depends on
    terms: frozenset    # the same identities, grouped (see trace.py)
    node: exp.Expression


def num(x) -> str:
    if x is None:
        return "nothing"
    if not isinstance(x, (int, Decimal)):  # those two are exact
        x = float(x)
    if not math.isfinite(x):
        return str(x)
    return f"{round(x):,}" if abs(x - round(x)) < 0.005 else f"{x:,.2f}"


def is_condition(node) -> bool:
    return isinstance(node.unnest(), (exp.Predicate, exp.Connector, exp.Not))


def rows(n: int, label: str, verb: str = "") -> str:
    """rows(1, "orders", "appear") -> "1 row from orders appears"."""
    if verb and n == 1:
        verb = {"are": "is", "have": "has"}.get(verb, verb + "s")
    return f"{n:,} row{'' if n == 1 else 's'} from {label}{' ' + verb if verb else ''}"


def terms(node, sign=1):
    """a - (b + c)  ->  [(1, a), (-1, b), (-1, c)]"""
    if isinstance(node, exp.Paren):
        return terms(node.this, sign)
    if isinstance(node, exp.Add):
        return terms(node.this, sign) + terms(node.expression, sign)
    if isinstance(node, exp.Sub):
        return terms(node.this, sign) + terms(node.expression, -sign)
    return [(sign, node)]


class Checker:
    def __init__(self, tracer: Tracer):
        self.t = tracer
        self.dropped: set = set()  # (scope, alias) whose unmatched rows a total has reported
        self.ladders: dict = {}    # what steps() found, because each finding needs it again
        self.last_frame = None
        self.in_days = False       # the last frame held time differences, now in days

    def one(self, sql):
        return self.t.run(sql).fetchone()

    def scope(self, scope: Scope) -> list[Result]:
        seen: dict = {}
        out = []
        for part, node in totals(scope.select):
            text = self.written(scope, node)
            if isinstance(node, exp.Window):
                res = seen.get(text) or self.window(scope, node, text)
            else:
                res = self.aggregate(scope, node, text, shown_only=part != "HAVING")
            if part == "HAVING":
                # It decides which groups are hidden, so it can be wrong when the shown total is not.
                res.where = join_labels(scope.label, part)
            if text not in seen or (part == "HAVING" and res.kinds() != seen[text].kinds()):
                seen.setdefault(text, res)
                out.append(res)
        missing = self.missing_groups(scope)
        return out + ([missing] if missing else [])

    def skipped(self) -> list[Result]:
        return [Result(plain(node), where, status="unknown", reason=reason)
                for where, node, reason in self.t.skipped]

    @staticmethod
    def written(scope, agg) -> str:
        if len(scope.sources) == 1:  # SUM(orders.total) -> SUM(total)
            agg = agg.copy()
            for c in agg.find_all(exp.Column):
                c.set("table", None)
        return plain(agg)

    # -- the rows behind the totals ----------------------------------------------

    def frame(self, scope, values: dict, by=None, shown_only=True) -> tuple[str, list]:
        """The joined and filtered rows, before they are grouped. `by` replaces the GROUP BY columns."""
        s = scope.select
        body = exp.Select()
        for key in ("from_", "from", "joins", "laterals", "where"):
            if s.args.get(key):
                body.set(key, s.args[key].copy() if not isinstance(s.args[key], list)
                         else [x.copy() for x in s.args[key]])
        groups = group_keys(s) if by is None else by
        keys = []
        for i, g in enumerate(groups):
            keys.append(f"g{i}")
            body.append("expressions", exp.alias_(g.copy(), f"g{i}", quoted=True))
        for name, sql in values.items():
            body.append("expressions", exp.maybe_parse(f"{sql} AS {quote(name)}", dialect="duckdb"))
        if self.last_frame:
            self.t.run(f"DROP TABLE {quote(self.last_frame)}")  # it can be much larger than the files
        name = self.last_frame = self.t.fresh()
        self.in_days = False
        self.t.run(f"CREATE OR REPLACE TEMP TABLE {quote(name)} AS {body.sql('duckdb')}")
        for column, kind, *_ in self.t.run(f"DESCRIBE {quote(name)}").fetchall():
            if column in values and kind == "BOOLEAN":  # a true/false column can be added, but not subtracted
                self.t.run(f"ALTER TABLE {quote(name)} ALTER {quote(column)} TYPE INTEGER")
            if column in values and kind == "INTERVAL":
                self.t.run(f"ALTER TABLE {quote(name)} ALTER {quote(column)} TYPE DOUBLE USING epoch({quote(column)}) / 86400")
                self.in_days = True
        having = s.args.get("having")
        if having is not None and keys and by is None and shown_only:  # only look at the groups the query shows
            kept = s.copy()
            for key in ("order", "limit", "offset", "qualify", "distinct"):
                kept.set(key, None)
            kept.set("expressions", [exp.alias_(g.copy(), k, quoted=True) for g, k in zip(groups, keys)])
            same = " AND ".join(f"k.{k} IS NOT DISTINCT FROM f.{k}" for k in keys)
            self.t.run(f"DELETE FROM {quote(name)} f WHERE NOT EXISTS "
                       f"(SELECT 1 FROM ({kept.sql('duckdb')}) k WHERE {same})")
        return name, keys

    # -- one aggregate -------------------------------------------------------------

    def window(self, scope: Scope, node, text: str) -> Result:
        """SUM(x) OVER (PARTITION BY y): each part is a group, and there is no single value to show."""
        res = Result(text, scope.label)
        if node.args.get("alias"):
            return self.unknown(res, "it uses a named window")
        if group_keys(scope.select) or any(aggregates(e) for e in scope.select.expressions):
            return self.unknown(res, "it uses a window function on grouped rows")
        res = self.aggregate(scope, node.this, text, by=node.args.get("partition_by") or [])
        res.value = res.once = res.repeated_for = None
        return res

    def missing_groups(self, scope: Scope) -> Result | None:
        """GROUP BY product after a join: a product with no match is not shown as 0, it is not shown."""
        if has_subtotals(scope.select):
            return None
        keys = group_keys(scope.select)
        for alias in dict.fromkeys(c.table for k in keys for c in k.find_all(exp.Column)):
            source = scope.relation(alias)
            mine = [k for k in keys if {c.table for c in k.find_all(exp.Column)} == {alias} and
                    not k.find(exp.Query, exp.Subquery)]
            if source is None or not mine or (id(scope), alias) in self.dropped:
                continue  # the last: a total has already said that these rows have no match
            steps = self.steps(scope, Rid(alias, "rowid"))
            for (_, before), (src, after) in zip(steps or [], (steps or [])[1:]):
                if src.join.kind in ("SEMI", "ANTI"):
                    continue
                cols = ", ".join(k.sql("duckdb") for k in mine)
                some = " OR ".join(f"{k.sql('duckdb')} IS NOT NULL" for k in mine)
                found = f"SELECT DISTINCT {cols} FROM {quote(source.name)} AS {quote(alias)} " \
                        f"WHERE ({some}) AND {quote(alias)}.rowid IN (SELECT id FROM {{}})"
                lost, _, _ = self.lost(scope, Rid(alias, "rowid"), src, before, after)
                gone = self.t.run(f"{found.format(lost)} EXCEPT {found.format(after)} ORDER BY ALL").fetchall()
                if gone:
                    names = "; ".join(", ".join(f"{plain(k)} = {show(x)}" for k, x in zip(mine, g)) for g in gone[:3])
                    more = f"; and {len(gone) - 3} more" if len(gone) > 3 else ""
                    what, has = ("1 group is", "it has") if len(gone) == 1 else (f"{len(gone):,} groups are", "they have")
                    res = Result(f"GROUP BY {', '.join(plain(k) for k in mine)}", scope.label, status="info")
                    res.add("note", f"{what} missing ({names}{more}), because {has} no match in "
                                    f"{others(scope, src, Rid(alias, 'rowid'))}")
                    return res
        return None

    def aggregate(self, scope: Scope, agg, text: str, by=None, shown_only=True, whole=False) -> Result:
        res = Result(text, scope.label)
        view = {"by": by, "shown_only": shown_only}
        if has_subtotals(scope.select):
            return self.unknown(res, "it uses ROLLUP, CUBE or GROUPING SETS")
        cond, inner = None, agg
        if isinstance(agg, exp.Filter):
            cond, inner = agg.expression.this, agg.this
        if isinstance(inner, UNAFFECTED) or distinct_list(inner):
            return self.picked(scope, res, inner, cond, view)
        if not isinstance(inner, (exp.Sum, exp.Avg, exp.Count, exp.CountIf)):
            name = inner.name if isinstance(inner, exp.AnonymousAggFunc) else inner.key
            return self.unknown(res, f"Miscount does not know {name.upper()} yet")

        arg = inner.this
        distinct = isinstance(arg, exp.Distinct)
        if distinct:
            if len(arg.expressions) != 1:
                return self.unknown(res, "it counts several columns at once")
            arg = arg.expressions[0]
        elif isinstance(inner, exp.Count) and inner.expressions:
            return self.unknown(res, "it counts several columns at once")

        def guarded(node_sql):
            return f"CASE WHEN {cond.sql('duckdb')} THEN {node_sql} END" if cond is not None else node_sql

        if isinstance(inner, exp.Count) and (arg is None or isinstance(arg, (exp.Star, exp.Literal))):
            return self.counting(scope, res, guarded("1"), view)
        if arg.find(exp.Query, exp.Subquery):
            return self.unknown(res, "it uses a subquery as a value")
        if isinstance(inner, exp.CountIf):
            return self.counting(scope, res, guarded(f"CASE WHEN {arg.sql('duckdb')} THEN 1 END"), view)
        if isinstance(inner, exp.Sum) and not distinct and is_condition(arg):  # SUM(status = 'paid') counts rows
            return self.counting(scope, res, guarded(f"CASE WHEN {arg.sql('duckdb')} THEN 1 ELSE 0 END"), view)
        if isinstance(inner, exp.Sum) and not distinct and self.t.origin(scope, arg) == frozenset():
            return self.counting(scope, res, guarded(arg.sql("duckdb")), view)  # SUM(CASE WHEN ... THEN 1 ELSE 0 END)
        if isinstance(inner, (exp.Avg, exp.Count)) and not distinct and arg.find(exp.Column) and \
                (is_condition(arg) or self.t.origin(scope, arg) == frozenset()):
            if isinstance(inner, exp.Count):  # COUNT(CASE WHEN ... THEN 1 END)
                return self.counting(scope, res, guarded(f"CASE WHEN {arg.sql('duckdb')} IS NOT NULL THEN 1 END"), view)
            if len({c.table for c in arg.find_all(exp.Column)}) > 1:
                return self.counting(scope, res, guarded(arg.sql("duckdb")), view, inner)
            # AVG(CASE WHEN o.late THEN 1 ELSE 0 END), the share of late orders, is about orders rows.

        items = []
        split = isinstance(inner, exp.Sum) and not distinct and not whole
        full = arg.sql("duckdb")
        for sign, node in (terms(arg) if split else [(1, arg)]):
            if split and not node.find(exp.Column) and len(terms(arg)) > 1:
                return self.unknown(res, "it adds a fixed number to each row")
            got = self.t.origin(scope, node)
            if (isinstance(inner, exp.Count) and isinstance(got, Unknown)) or not got:
                # Where the value came from does not matter for a count or a share, only which row it is on.
                tables = {c.table for c in node.find_all(exp.Column)}
                if len(tables) == 1 and scope.relation(*tables) is not None:
                    got = frozenset([frozenset([Rid(*tables, "rowid")])])
            if isinstance(got, Unknown):
                return self.unknown(res, got.reason)
            if not got:
                return self.unknown(res, "it does not use a column from your files")
            if not split:
                got = frozenset([flat(got)])  # AVG(r.day - o.day) is about each r row, even when o repeats
            sql = node.sql("duckdb")
            if isinstance(inner, exp.Count) and not distinct:
                sql = f"CASE WHEN {sql} IS NOT NULL THEN 1 END"
            elif sign < 0:
                sql = f"-({sql})"
            items.append(Item(sql, tuple(sorted(flat(got), key=lambda r: (r.alias, r.column))), got, node))

        values, rid_cols = {}, {}
        for item in items:
            for rid in item.ids:
                rid_cols.setdefault(rid, f"r{len(rid_cols)}")
        for rid, col in rid_cols.items():
            values[col] = f"{quote(rid.alias)}.{quote(rid.column)}"
        many = len(items) > 1
        for i, item in enumerate(items):
            v = item.value
            if many:  # a - b is blank when b is blank, and then a is not counted either
                values[f"w{i}"] = guarded(v)
                v = f"CASE WHEN ({full}) IS NOT NULL THEN {v} END"
            values[f"v{i}"] = guarded(v)
        if isinstance(inner, exp.Avg):  # to tell apart the rows that found no match
            for i, x in enumerate(x for x in scope.sources if x.relation is not None and
                                  (x.join is None or x.join.kind not in ("SEMI", "ANTI"))):
                values[f"b{i}"] = f"{quote(x.alias)}.rowid"
        f, keys = self.frame(scope, values, **view)
        f = quote(f)
        if many and len({item.terms for item in items}) == 1 and \
                not self.one(f"SELECT count(*) FROM {f} WHERE v0 IS NULL AND ({' OR '.join(f'w{i} <> 0' for i in range(len(items)))})")[0]:
            # price + freight, both from the same rows and never blank: one value, one message.
            return self.aggregate(scope, agg, text, by, shown_only, whole=True)

        if isinstance(inner, exp.Avg):
            res.value = self.one(f"SELECT avg({'DISTINCT ' if distinct else ''}v0) FROM {f}")[0]
        elif distinct:
            fn = "count" if isinstance(inner, exp.Count) else "sum"
            by = f" GROUP BY {', '.join(keys)}" if keys else ""
            res.value = self.one(f"SELECT sum(v) FROM (SELECT {fn}(DISTINCT v0) v FROM {f}{by})")[0]
        else:
            res.value = self.one("SELECT " + " + ".join(
                f"coalesce(sum(v{i}), 0)" for i in range(len(items))) + f" FROM {f}")[0]
            if self.one(f"SELECT count(v0) FROM {f}")[0] == 0 and not isinstance(inner, exp.Count):
                res.value = None

        if self.in_days:
            res.add("note", "Time differences are shown in days")
        good = res.value
        for i, item in enumerate(items):
            chosen = self.identity(f, f"v{i}", keys, [frozenset(rid_cols[r] for r in t) for t in item.terms])
            if chosen is None:
                labels = " and ".join(sorted({scope.label_of(r) for r in item.ids}))
                return self.unknown(res, f"rows from {labels} repeat in different ways here")
            rid = item.ids[[rid_cols[r] for r in item.ids].index(chosen[0])]
            name = plain(item.node) if many else ""
            if distinct:
                good = self.distinct(res, scope, f, keys, chosen, inner)
            else:
                extra = self.repeats(res, scope, f, f"v{i}", keys, chosen, rid, inner, name)
                if extra is None:
                    if isinstance(inner, exp.Count):  # COUNT(CASE WHEN ... THEN o.id ELSE 0 END) counts every row
                        res.status, res.reason, res.findings = "ok", "", []
                        return self.counting(scope, res, item.value if cond is None else guarded(item.value), view)
                    return res
                good = (extra if isinstance(inner, exp.Avg) else
                        None if good is None else good - extra)
            if many:
                self.blanks(res, f, i, chosen, scope.label_of(rid), name)
            self.left_out(res, scope, rid, item, f, chosen, inner, distinct, cond, name)
        if any(x.kind in ("twice", "merged") for x in res.findings):
            res.once = good
        return res

    def picked(self, scope, res, inner, cond, view) -> Result:
        """MIN, MAX and distinct lists pick each value once: repetition cannot change them, but a join leaving rows out can."""
        res.add("note", "Repeated rows cannot change this.")
        node = inner.this
        if isinstance(node, exp.Order):
            node = node.this
        node = node.expressions[0] if isinstance(node, exp.Distinct) else node
        got = self.t.origin(scope, node)
        if isinstance(got, Unknown) or not got or node.find(exp.Query, exp.Subquery):
            res.add("note", "Miscount cannot tell if a join left rows out here")
            res.status = "info"
            return res
        ids = sorted(flat(got), key=lambda r: (r.alias, r.column))
        value = node.sql("duckdb")
        names = {f"r{i}": f"{quote(r.alias)}.{quote(r.column)}" for i, r in enumerate(ids)}
        guarded = f"CASE WHEN {cond.sql('duckdb')} THEN {value} END" if cond is not None else value
        f, _ = self.frame(scope, {**names, "v0": guarded}, **view)
        for i, rid in enumerate(ids):
            self.left_out(res, scope, rid, Item(value, (rid,), got, node), quote(f), [f"r{i}"],
                          exp.Avg(this=node), False, cond, "")
        if any(x.kind != "note" for x in res.findings):  # worth knowing, but it may well be on purpose
            for x in res.findings:
                x.kind = "note"
            res.status = "info"
        return res

    @staticmethod
    def unknown(res, reason) -> Result:
        res.status, res.reason, res.findings = "unknown", reason, []
        return res

    # -- counted twice --------------------------------------------------------------

    def identity(self, f, v, keys, terms):
        """The identity that should appear once per group. None when that is a judgement call."""
        cols = sorted(flat(terms))
        if len(cols) == 1:
            return cols
        used = f"FROM {f} WHERE {v} IS NOT NULL AND {v} <> 0"

        def repeats(ids):
            by = ", ".join(keys + ids)
            some = " OR ".join(f"{c} IS NOT NULL" for c in ids)
            return self.one(f"SELECT count(*) FROM (SELECT 1 {used} AND ({some}) GROUP BY {by} "
                            "HAVING count(*) > 1)")[0] > 0

        once = [c for c in cols if not repeats([c])]
        if all(set(term) & set(once) for term in terms):
            # Prefer the row that is always there: with a LEFT JOIN the other side can be blank.
            return [min(once, key=lambda c: self.one(f"SELECT count(*) {used} AND {c} IS NULL")[0])]
        return cols if repeats(cols) else None

    def repeats(self, res, scope, f, v, keys, ids, rid, inner, name):
        """Report repeats. Returns the surplus (for AVG: the corrected average), or None if unsure."""
        label = scope.label_of(rid)
        by = ", ".join(keys + ids)
        no_blank = " AND ".join(f"{c} IS NULL" for c in ids)
        used = f"FROM {f} WHERE {v} IS NOT NULL AND {v} <> 0"
        if self.one(f"SELECT count(*) {used} AND {no_blank}")[0]:
            self.unknown(res, f"some values are added where there is no {label} row")
            return None
        single = by
        if isinstance(inner, exp.Avg):
            used = f"FROM {f} WHERE {v} IS NOT NULL"  # a repeated row matters even when its value is 0
            if not self.zeros_are_separate(f"{used} AND {no_blank}", f, keys):
                self.unknown(res, f"some rows without a match in {label} repeat")
                return None
            single += f", CASE WHEN {no_blank} THEN rowid END"
        self.t.run(f"CREATE OR REPLACE TEMP TABLE __miscount_rep AS SELECT {by}, count(*) n, sum({v}) s, "
                   f"min({v}) lo, max({v}) hi {used} GROUP BY {single}")
        again, extra, differs = self.one(
            "SELECT count(*) FILTER (n > 1), coalesce(sum(s - lo) FILTER (n > 1), 0), "
            "count(*) FILTER (n > 1 AND lo <> hi) FROM __miscount_rep")
        if differs:
            self.unknown(res, f"a repeated {label} row has a different value each time")
            return None
        prefix = f"{name}: " if name else ""
        if again:
            cause, partner = self.culprit(scope, rid)
            if partner and not name and isinstance(inner, (exp.Sum, exp.Count)):
                res.repeated_for = (label, partner)
            if isinstance(inner, exp.Avg):
                same = num(res.value) == num(self.one("SELECT avg(lo) FROM __miscount_rep")[0])
                effect = "which shifts the average" if not same else \
                    "which can shift the average of a group" if keys else "but the average is the same here"
                text = f"{prefix}{rows(again, label, 'are')} {cause}, {effect}"
            else:
                text = f"{prefix}{rows(again, label, 'are')} {cause}"
            res.add("twice", text, None if isinstance(inner, exp.Avg) else extra)
            if keys and not isinstance(inner, exp.Avg):
                worst = self.t.run(f"SELECT {', '.join(keys)}, sum(s - lo) x FROM __miscount_rep WHERE n > 1 "
                                   f"GROUP BY {', '.join(keys)} ORDER BY abs(x) DESC, {', '.join(keys)}").fetchall()
                shown = "; ".join(f"{', '.join(show(k) for k in w[:-1])}: {num(w[-1])}" for w in worst[:3])
                more = f"; and {len(worst) - 3} more groups" if len(worst) > 3 else ""
                res.add("note", f"By group: {shown}{more}")
        if keys and not isinstance(inner, exp.Avg):
            many, over = self.one(
                f"SELECT count(*), coalesce(sum(t - lo), 0) FROM (SELECT {', '.join(ids)}, sum(lo) t, min(lo) lo, "
                f"count(*) n, count(DISTINCT lo) d FROM __miscount_rep GROUP BY {', '.join(ids)}) WHERE n > 1 AND d = 1")
            if many:
                res.add("overlap", f"{prefix}{rows(many, label, 'are')} in more than one group. "
                                   "Each group can be right, but do not add the groups together", over)
        if isinstance(inner, exp.Avg):
            return self.one("SELECT avg(lo) FROM __miscount_rep")[0]
        return extra

    def zeros_are_separate(self, blank, f, keys) -> bool:
        """AVG(COALESCE(v.n, 0)) after a LEFT JOIN: the people without visits have no visits row to follow.
        They are right as they are when each one is a different row of some other table."""
        n = self.one(f"SELECT count(*) {blank}")[0]
        others = [c for c, *_ in self.t.run(f"DESCRIBE {f}").fetchall() if re.fullmatch(r"b\d+", c)]
        return not n or any(self.one(f"SELECT count(*) FROM (SELECT DISTINCT {', '.join(keys + [c])} {blank} "
                                     f"AND {c} IS NOT NULL)")[0] == n for c in others)

    def distinct(self, res, scope, f, keys, ids, inner):
        if isinstance(inner, exp.Count):
            return res.value
        by = ", ".join(keys + ids)
        by_group = ", ".join(keys) or "()"
        if isinstance(inner, exp.Avg):
            once = f"(SELECT {by}, any_value(v0) lo FROM {f} WHERE v0 IS NOT NULL GROUP BY {by})"
            if self.one(f"SELECT count(*) FROM (SELECT avg(lo) a, avg(DISTINCT lo) b FROM {once} GROUP BY {by_group}) "
                        "WHERE abs(a - b) > 1e-9")[0]:
                res.add("merged", "DISTINCT treats different rows with the same value as one row")
            return self.one(f"SELECT avg(lo) FROM {once}")[0]
        should, lost = self.one(
            f"SELECT sum(a), sum(a - b) FROM (SELECT sum(lo) a, sum(DISTINCT lo) b FROM "
            f"(SELECT {by}, any_value(v0) lo FROM {f} WHERE v0 IS NOT NULL GROUP BY {by}) "
            f"GROUP BY {by_group})") if keys else self.one(
            f"SELECT sum(lo), sum(lo) - sum(DISTINCT lo) FROM (SELECT any_value(v0) lo FROM {f} "
            f"WHERE v0 IS NOT NULL GROUP BY {by})")
        if lost and abs(float(lost)) > 1e-9:
            res.add("merged", "DISTINCT treats different rows with the same value as one row", lost)
        return should

    def blanks(self, res, f, i, ids, label, name):
        by = ", ".join(ids)
        n, lost = self.one(f"SELECT count(*), sum(w) FROM (SELECT {by}, any_value(w{i}) w FROM {f} "
                           f"GROUP BY {by} HAVING count(v{i}) = 0 AND any_value(w{i}) <> 0)")
        if n:
            res.add("blank", f"{name}: {rows(n, label, 'are')} skipped because another part of the sum is blank", lost)

    # -- left out ---------------------------------------------------------------------

    def steps(self, scope: Scope, rid: Rid):
        """How often each row of `rid` appears after each join: [(join, table of (id, n))]."""
        key = (id(scope), rid)
        if key not in self.ladders:
            self.ladders[key] = self.climb(scope, rid)
        return self.ladders[key]

    def climb(self, scope: Scope, rid: Rid):
        start = scope.index(rid.alias)
        for s in scope.sources[1:]:
            on = s.join.args.get("on")
            if s.join.args.get("using") or (on is None and not explicit_cross(s.join)):
                return None  # FROM a, b WHERE ...: the join and the filter cannot be told apart
        if scope.select.args.get("laterals"):
            return None
        keep = " AND ".join(f"({c.sql('duckdb')})" for c in self.own_filters(scope, rid.alias)) or "true"
        ref = f"{quote(rid.alias)}.{quote(rid.column)}"
        source = scope.relation(rid.alias)
        first = f"SELECT {ref} id, count(*) n FROM {quote(source.name)} AS {quote(rid.alias)} " \
                f"WHERE {keep} AND {ref} IS NOT NULL GROUP BY 1"
        out = [(None, self.temp(first))]
        from_ = scope.select.args.get("from_") or scope.select.args.get("from")
        for k in range(max(start, 1), len(scope.sources)):
            joins = " ".join(s.join.sql("duckdb") if s.join.sql("duckdb").strip()[0] != ","
                             else f"CROSS JOIN {s.join.this.sql('duckdb')}" for s in scope.sources[1:k + 1])
            sql = f"SELECT {ref} id, count(*) n {from_.sql('duckdb')} {joins} " \
                  f"WHERE {keep} AND {ref} IS NOT NULL GROUP BY 1"
            out.append((scope.sources[k], self.temp(sql)))
        return out

    def temp(self, sql) -> str:
        name = self.t.fresh()
        self.t.run(f"CREATE OR REPLACE TEMP TABLE {quote(name)} AS {sql}")
        return quote(name)

    def own_filters(self, scope, alias):
        """Conditions that only look at this table. Rows they remove were left out on purpose."""
        aliases = {s.alias for s in scope.sources}
        conds = []
        where = scope.select.args.get("where")
        if where is not None:
            conds += list(where.this.flatten() if isinstance(where.this, exp.And) else [where.this])
        me = scope.sources[scope.index(alias)]
        if me.join is not None and me.join.args.get("on") is not None and me.join.side not in ("RIGHT", "FULL"):
            on = me.join.args["on"]
            conds += list(on.flatten() if isinstance(on, exp.And) else [on])
        out = []
        for c in conds:
            used = {col.table for col in c.find_all(exp.Column)}
            if alias in used and not (used & aliases) - {alias} and not c.find(exp.Window):
                out.append(c)
        return out

    def culprit(self, scope: Scope, rid: Rid) -> tuple[str, str]:
        """("repeated by the join to payments", "payments"). The name is "" when it is not one join."""
        steps = self.steps(scope, rid)
        if steps is None:
            return "repeated by a join", ""
        if self.one(f"SELECT coalesce(max(n), 0) FROM {steps[0][1]}")[0] > 1:
            rel = scope.relation(rid.alias)
            if rel.scope is not None and rid.column in rel.inner:
                text, partner = self.culprit(rel.scope, rel.inner[rid.column])
                return f"{text} in {rel.label}", partner
            return f"repeated in {rel.label}", ""
        found = [src for (_, before), (src, after) in zip(steps, steps[1:])
                 if self.one(f"SELECT count(*) FROM {after} a JOIN {before} b USING (id) WHERE a.n > b.n")[0]]
        if not found:
            return "repeated by a join", ""
        text = f"repeated by the join to {' and '.join(others(scope, src, rid) for src in found)}"
        if len(found) != 1:
            return text, ""
        # Is it one row for each row of that table? Not when those rows repeat as well.
        partner = found[0] if found[0].alias != rid.alias else scope.sources[0]
        if partner.relation is None or (found[0].alias == rid.alias and scope.index(rid.alias) != 1):
            return text, ""
        there = self.steps(scope, Rid(partner.alias, "rowid"))
        once = self.one(f"SELECT coalesce(max(n), 0) FROM {there[-1][1]}")[0] <= 1
        return text, partner.relation.label if once else ""

    def left_out(self, res, scope, rid, item, f, ids, inner, distinct, cond, name):
        label = scope.label_of(rid)
        prefix = f"{name}: " if name else ""
        steps = self.steps(scope, rid)
        source = scope.relation(rid.alias)
        if steps is None:
            total = self.one(f"SELECT count(DISTINCT {quote(rid.column)}) FROM {quote(source.name)}")[0]
            kept = self.one(f"SELECT count(DISTINCT {ids[0]}) FROM {f}")[0]
            if total > kept:
                res.add("note", f"{prefix}{rows(total - kept, label, 'are')} not used. The query joins tables with "
                                "commas, so Miscount cannot tell if a join or a filter removed them")
            return
        filtered = 0
        for (_, before), (src, after) in zip(steps, steps[1:]):
            lost, n, unwanted = self.lost(scope, rid, src, before, after)
            filtered += unwanted
            if not n:
                continue
            amount = None
            worth = None if src.join.kind in ("SEMI", "ANTI") else self.worth(scope, rid, src, lost, item, inner, cond)
            if worth is not None:
                n, amount = worth
                if not n:
                    continue  # these rows would have added nothing
                if distinct or isinstance(inner, exp.Avg) or amount == n:
                    amount = None  # for a count, the text already says it
            if src.join.kind in ("SEMI", "ANTI"):
                res.add("note", f"{prefix}{rows(n, label, 'are')} removed by {describe(src)}, as asked")
            else:
                res.add("left_out", f"{prefix}{rows(n, label, 'have')} no match in {others(scope, src, rid)}", amount)
                self.dropped.add((id(scope), rid.alias))
        self.earlier(res, scope, rid, item, inner, distinct, cond, prefix)
        eligible = self.one(f"SELECT count(*) FROM {steps[-1][1]}")[0]
        everything = self.one(f"SELECT count(DISTINCT {quote(rid.column)}) FROM {quote(source.name)}")[0]
        first = self.one(f"SELECT count(*) FROM {steps[0][1]}")[0]
        kept = self.one(f"SELECT count(DISTINCT {ids[0]}) FROM {f}")[0]
        filtered += (everything - first) + max(eligible - kept, 0)
        prefix = ""  # the same for each part of a sum
        if filtered and not kept:
            # A count of 0 speaks for itself, and checks for bad rows hope for it. An empty SUM is blank.
            res.add("note" if res.value == 0 else "empty", f"{prefix}Your filters remove every {label} row")
        elif filtered:
            text = f"Your filters leave out {rows(filtered, label)}"
            if all(f.text != text for f in res.findings):
                res.add("note", text)

    def without(self, scope, rid, src) -> tuple[str, set]:
        """FROM for a `rid` row that found no match in `src`: that side is there, but all blank."""
        near = {s.alias: set() for s in scope.sources}
        for s in scope.sources[1:]:
            for a in {c.table for c in s.join.args["on"].find_all(exp.Column)} & set(near) if s.join.args.get("on") else ():
                near[a].add(s.alias)
                near[s.alias].add(a)
        at = scope.index(src.alias)
        # Its own join: everything on the other side. A later join: that table, and what hangs off it.
        gone, todo = set(), list(near[rid.alias]) if src.alias == rid.alias else [src.alias]
        while todo:
            a = todo.pop()
            if a in gone or a == rid.alias or (src.alias != rid.alias and scope.index(a) < at):
                continue
            gone.add(a)
            todo += near[a]
        gone = {a for a in gone if scope.relation(a) is not None}
        tables = [f"{quote(scope.relation(rid.alias).name)} AS {quote(rid.alias)}"]
        tables += [f"LEFT JOIN {quote(scope.relation(a).name)} AS {quote(a)} ON false" for a in sorted(gone)]
        return " ".join(tables), gone

    def lost(self, scope, rid, src, before, after) -> tuple[str, int, int]:
        """The rows this join dropped: (table of ids, how many, how many more a filter removes anyway).

        In orders JOIN payments WHERE payments.method = 'card', an unpaid order was never wanted.
        But <> only says what to drop, so WHERE payments.method <> 'cash' does not explain a missing one.
        """
        ids = self.temp(f"SELECT id FROM {before} WHERE id NOT IN (SELECT id FROM {after})")
        n = self.one(f"SELECT count(*) FROM {ids}")[0]
        where = scope.select.args.get("where")
        if not n or where is None or src.join.kind in ("SEMI", "ANTI"):
            return ids, n, 0
        tables, gone = self.without(scope, rid, src)
        ref = f"{quote(rid.alias)}.{quote(rid.column)}"
        for c in where.this.flatten() if isinstance(where.this, exp.And) else [where.this]:
            used = {col.table for col in own(c, exp.Column)}
            if used & gone and used <= gone | {rid.alias} and not excludes(c):
                try:
                    ids = self.temp(f"SELECT DISTINCT {ref} id FROM {tables} WHERE {ref} IN (SELECT id FROM {ids}) "
                                    f"AND ({c.sql('duckdb')})")
                except Problem:
                    continue  # a subquery that needs the other tables
        kept = self.one(f"SELECT count(*) FROM {ids}")[0]
        return ids, kept, n - kept

    def worth(self, scope, rid, src, ids, item, inner, cond):
        """(rows that would have added something, their amount or None), or None if that is not known."""
        tables, gone = self.without(scope, rid, src)
        node, known = item.node.copy(), True

        def visit(n):
            """In a CASE, only the branches supply the value. The conditions see the blank side."""
            nonlocal known
            if isinstance(n, (exp.Case, exp.If, exp.Paren)):
                for part in value_parts(n):
                    visit(part)
            elif any(c.table in gone for c in n.find_all(exp.Column)):
                known = False
                one = exp.Literal.number(1)
                return one if n is node else n.replace(one)
            return n

        node = visit(node)
        used = {c.table for c in node.find_all(exp.Column)} | {c.table for c in cond.find_all(exp.Column)} \
            if cond is not None else {c.table for c in node.find_all(exp.Column)}
        if not used <= gone | {rid.alias}:
            return None
        v = node.sql("duckdb")
        if isinstance(inner, exp.Count):
            v = f"CASE WHEN {v} IS NOT NULL THEN 1 END"
        elif item.value.startswith("-("):
            v = f"-({v})"
        if cond is not None:
            v = f"CASE WHEN {cond.sql('duckdb')} THEN {v} END"
        ref = f"{quote(rid.alias)}.{quote(rid.column)}"
        table = self.temp(f"SELECT {ref} id, any_value({v}) v FROM {tables} WHERE {ref} IN (SELECT id FROM {ids}) GROUP BY 1")
        if isinstance(inner, exp.Avg):
            return self.one(f"SELECT count(v), NULL FROM {table}")
        n, amount = self.one(f"SELECT count(*) FILTER (v::DOUBLE <> 0), sum(v::DOUBLE) FROM {table}")
        return n, amount if known else None

    def earlier(self, res, scope, rid, item, inner_fn, distinct, cond, prefix):
        """Rows that a join inside a WITH block or subquery had already dropped."""
        rel = scope.relation(rid.alias)
        if rel.scope is None or rid.column not in rel.inner:
            return
        inner = rel.inner[rid.column]
        steps = self.steps(rel.scope, inner)
        label = rel.ids[rid.column]
        item, cond = inside(item, rel, rid.alias), cond and rewritten(cond, rel, rid.alias)
        for (_, before), (src, after) in zip(steps or [], (steps or [])[1:]):
            ids, n, _ = self.lost(rel.scope, inner, src, before, after)
            if not n or src.join.kind in ("SEMI", "ANTI"):
                continue
            worth = item and cond is not False and self.worth(rel.scope, inner, src, ids, item, inner_fn, cond)
            amount = None
            if worth:
                n, amount = worth
                if not n:
                    continue
                if distinct or isinstance(inner_fn, exp.Avg) or amount == n:
                    amount = None
            res.add("left_out", f"{prefix}{rows(n, label, 'have')} no match in "
                                f"{others(rel.scope, src, inner)} (inside {rel.label})", amount)
        self.earlier(res, rel.scope, inner, item, inner_fn, distinct, cond or None, prefix)

    # -- COUNT(*) -----------------------------------------------------------------------

    def counting(self, scope, res, value, view, average=None) -> Result:
        """COUNT(*) and friends count joined rows. Say which rows those are, and which are missing.
        `average` is the AVG when it is a share, such as AVG(CASE WHEN late THEN 1 ELSE 0 END)."""
        rids = [Rid(s.alias, c) for s in scope.sources if s.relation is not None and
                (s.join is None or s.join.kind not in ("SEMI", "ANTI")) for c in s.relation.ids]
        if not rids:
            return self.unknown(res, "it does not count rows from your files")
        names = {f"r{i}": f"{quote(r.alias)}.{quote(r.column)}" for i, r in enumerate(rids)}
        f, _ = self.frame(scope, {**names, "v0": value}, **view)
        f = quote(f)
        total, used = ("avg(v0)", "v0 IS NOT NULL") if average else ("coalesce(sum(v0), 0)", "v0 <> 0")
        res.value, n = self.one(f"SELECT {total}, count(*) FILTER ({used}) FROM {f}")
        counts = [self.one(f"SELECT count(r{i}), count(DISTINCT r{i}) FROM {f} WHERE {used}")
                  for i in range(len(rids))]
        single = [i for i, (some, d) in enumerate(counts) if some == d == n]
        repeated = [(scope.label_of(r), d) for r, (some, d) in zip(rids, counts) if some > d]
        if single:
            # Rows that came through a WITH block are followed back to the file they came from.
            i = next((i for i in single if rids[i].column != "rowid"), single[0])
            node = exp.maybe_parse(value, dialect="duckdb")
            item = Item(value, (rids[i],), frozenset(), node)
            self.left_out(res, scope, rids[i], item, f, [f"r{i}"], average, False, None, "")
        if repeated:
            what = rows(n, scope.label_of(rids[single[0]])) if single else f"{n:,} joined rows"
            others_ = " or ".join(f"{d:,} from {label}" for label, d in repeated)
            res.add("note", f"This {'averages over' if average else 'counts'} {what}, not {others_}")
        if repeated and res.status == "ok":
            res.status = "info"
        return res


def rewritten(node, rel, alias):
    """An expression on a WITH block's columns, in terms of the tables inside it. False if it cannot be done."""
    select = rel.scope.select
    made = {e.alias_or_name: e.unalias() for e in select.expressions}
    if group_keys(select) or select.args.get("distinct") or any(aggregates(e) for e in select.expressions):
        return False
    for c in node.find_all(exp.Column):
        if c.table != alias or c.name not in made or made[c.name].find(exp.Window, exp.Query, exp.Subquery):
            return False
    return node.transform(lambda n: exp.paren(made[n.name].copy()) if isinstance(n, exp.Column) else n)


def inside(item, rel, alias):
    node = item and rewritten(item.node, rel, alias)
    return Item(item.value, item.ids, item.terms, node) if node else None


def excludes(condition) -> bool:
    """x <> 1, NOT IN (...) and NOT LIKE. IS NOT NULL is not one: it asks for a row that is there."""
    return condition.find(exp.NEQ) is not None or any(
        not isinstance(n.this.unnest(), exp.Is) for n in condition.find_all(exp.Not))


def explicit_cross(join) -> bool:
    return (join.kind or "").upper() == "CROSS"


def describe(src) -> str:
    table = src.relation.label if src.relation else src.alias
    how = " ".join(x for x in (src.join.side, src.join.kind if src.join.kind != "OUTER" else "") if x)
    return f"{(how + ' ') if how else ''}JOIN {table or 'UNNEST'}"


def others(scope, src, rid) -> str:
    """The table a row found no match in: the joined one, or the ones before it."""
    if src.alias != rid.alias:
        return src.relation.label if src.relation else src.alias
    before = scope.sources[:scope.index(src.alias)]
    names = [s.relation.label if s.relation else s.alias for s in before]
    return " and ".join(x for x in (", ".join(names[:-1]), names[-1]) if x)


def show(x) -> str:
    if x is None:
        return "(blank)"
    text = "".join(c if c.isprintable() else " " for c in str(x))  # it goes straight to a terminal
    return text.removesuffix(" 00:00:00")
