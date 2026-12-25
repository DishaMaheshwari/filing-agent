"""Layers 1-3 of the SQL guard: decide whether a model-written query may reach the database.

`validate_sql(sql)` parses the text with sqlglot and either returns a `GuardedSql` or raises
`UnsafeSql` carrying a short machine-readable `code`.

    1. Parse. Exactly one statement, and it must be a SELECT (or a UNION / INTERSECT / EXCEPT of
       SELECTs). The whole tree is searched, not just the top: a data-modifying CTE such as
       `WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x` has a SELECT at the top.
    2. Tables. Every table the query reads must be v_metrics. A name defined by a WITH clause in
       the same query is fine. Table functions (generate_series, unnest) are not tables here.
    3. LIMIT. Missing: add one. Larger than `max_limit`, ALL or NULL: lower it to `max_limit`.
    
Three more rules close gaps found while testing the parser: no SELECT ... INTO and no
FOR UPDATE / FOR SHARE, and no function that sqlglot does not know (pg_sleep, set_config,
pg_read_file, nextval, ...). Every ordinary analytic function is known to sqlglot.


The SQL that comes back is regenerated from the parsed tree, not the text the model wrote.
Run that, never the original: if sqlglot and Postgres ever read one string differently, what
was checked is still what runs.
    
This module is defence in depth and can have bugs. The guarantee is the database role used by
sql_exec: it has SELECT on v_metrics and nothing else.

Rejection codes (UnsafeSql.code): empty, too_long, parse_error, multiple_statements,
not_select, data_modifying, select_into, row_locking, table_not_allowed, no_table,
function_not_allowed, limit_not_supported.
    
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# For syntax it does not model (EXPLAIN ANALYZE ...) sqlglot logs a warning and parses a generic
# Command. We reject those anyway, so the warning is noise.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

ALLOWED_VIEW = "v_metrics"
ALLOWED_SCHEMAS = ("", "public")
MAX_LIMIT = 200
MAX_SQL_CHARS = 4000

def _node_types(*names: str) -> tuple[type, ...]:
    """sqlglot node classes by name, skipping any a future version renames."""
    return tuple(getattr(exp, name) for name in names if hasattr(exp, name))

# Data-changing statements. Only Insert/Update/Delete/Merge can sit inside a SELECT (in a CTE).
_DATA_MODIFYING = _node_types("Insert", "Update", "Delete", "Merge", "Command")
# Functions sqlglot knows, but have no place in this query: set-returning generators
# (a billion-row generate_series) and ones that report on the server
_DENIED_FUNCTIONS = _node_types(
    "ExplodingGenerateSeries", "GenerateSeries", "Unnest", "Explode",
    "CurrentVersion", "CurrentUser", "CurrentDatabase", "CurrentSchema", "SessionUser",
)

class UnsafeSql(Exception):
    """The query was refused. `code` says why in a word, `reason` in a sentence."""

    def __init__(self, code:str, reason:str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason

@dataclass(frozen=True)
class GuardedSql:
    """A query that passed the guard. `sql` is the regenerated text to execute."""

    sql: str
    limit: int
    limit_action: str  # "kept", "added" or "clamped"

def validate_sql(sql:str, *, max_limit: int = MAX_LIMIT) -> GuardedSql:
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSql("empty", "the query is empty")
    if len(sql) > MAX_SQL_CHARS:
        raise UnsafeSql("too_long", f"the query is longer than {MAX_SQL_CHARS} characters. Length of query: {len(sql)}")
    
    tree = _parse_single_statement(sql)
    _check_statement_type(tree)
    _check_no_side_effects(tree)
    _check_tables(tree)
    _check_functions(tree)
    tree, limit, action = _apply_limit(tree, max_limit)
    return GuardedSql(sql=tree.sql(dialect="postgres", comments=False), limit=limit, limit_action=action)

def _parse_single_statement(sql: str) -> exp.Expression:
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except SqlglotError as exc:
        raise UnsafeSql("parse_error", str(exc).splitlines()[0]) from exc
    statements = [s for s in statements if s is not None]
    if not statements:
        raise UnsafeSql("empty", "the query is empty")
    if len(statements)>1:
        raise UnsafeSql("multiple_statements", f"{len(statements)} statements found; send exactly one")
    return statements[0]

def _check_statement_type(tree: exp.Expression) -> None:
     # sqlglot is lenient: "this is not sql" parses (as a NOT expression), so the type check is
    # what refuses it, not the parser.
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise UnsafeSql("not_select", f"only a SELECT is allowed, got {type(tree).__name__}")

def _check_no_side_effects(tree: exp.Expression) -> None:
    for node in tree.find_all(*_DATA_MODIFYING):
        raise UnsafeSql("data_modifying", f"{type(node).__name__} inside the query is not allowed")
    for select in tree.find_all(exp.Select):
        if select.args.get("into"):
            raise UnsafeSql("select_into", "SELECT ... INTO creates a table")
        if select.args.get("locks"):
            raise UnsafeSql("row_locking", "FOR UPDATE / FOR SHARE is not allowed")

def _check_tables(tree: exp.Expression) -> None:
    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE) if cte.alias}
    if ALLOWED_VIEW in cte_names:
        raise UnsafeSql("table_not_allowed", f"a WITH clause may not define a name called {ALLOWED_VIEW}")

    reads_view = 0
    for table in tree.find_all(exp.Table):
        ident = table.this
        if not isinstance(ident, exp.Identifier):
            raise UnsafeSql("table_not_allowed", "only plain table names may be read, not table functions")
        quoted = bool(ident.args.get("quoted"))
        name = ident.name if quoted else ident.name.lower()    # Postgres folds unquoted names
        if not table.db and not table.catalog and ident.name.lower() in cte_names:
            continue                                            # a reference to a WITH name
        if table.catalog or table.db.lower() not in ALLOWED_SCHEMAS:
            raise UnsafeSql("table_not_allowed", f"schema {table.db or table.catalog!r} is not allowed")
        if name != ALLOWED_VIEW:
            raise UnsafeSql("table_not_allowed", f"table {ident.name!r} is not allowed; only {ALLOWED_VIEW} may be read")
        reads_view += 1
    if not reads_view:
        raise UnsafeSql("no_table", f"the query must read from {ALLOWED_VIEW}")


def _check_functions(tree: exp.Expression) -> None:
    for fn in tree.find_all(exp.Func):
        if isinstance(fn, exp.Anonymous):
            raise UnsafeSql("function_not_allowed", f"function {fn.name!r} is not allowed")
        if isinstance(fn, _DENIED_FUNCTIONS):
            raise UnsafeSql("function_not_allowed", f"{type(fn).__name__} is not allowed")


def _apply_limit(tree: exp.Expression, max_limit: int) -> tuple[exp.Expression, int, str]:
    limit = tree.args.get("limit")
    if limit is None:
        return tree.limit(max_limit), max_limit, "added"
    if not isinstance(limit, exp.Limit):       # FETCH FIRST n ROWS ONLY lands here
        raise UnsafeSql("limit_not_supported", "use LIMIT n, not FETCH FIRST")
    value = limit.expression
    if isinstance(value, exp.Literal) and not value.is_string and value.name.isdigit():
        if int(value.name) <= max_limit:
            return tree, int(value.name), "kept"
        return tree.limit(max_limit), max_limit, "clamped"
    if isinstance(value, exp.Null) or (isinstance(value, exp.Var) and value.name.upper() == "ALL"):
        return tree.limit(max_limit), max_limit, "clamped"      # "no limit" becomes the cap
    raise UnsafeSql("limit_not_supported", "LIMIT must be a whole number")