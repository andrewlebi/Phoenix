import argparse
from uuid import uuid4

import psycopg

from phoenix.database.connection import connect


def expect_denied(conn: psycopg.Connection, statement: str) -> None:
    try:
        with conn.transaction(force_rollback=True):
            conn.execute(statement)
    except psycopg.errors.InsufficientPrivilege:
        return
    raise AssertionError(f"Unexpected permission: {statement}")


def check_access(local: bool) -> None:
    database = "phoenix_test" if local else "postgres"
    marker = f"TEST_{uuid4().hex}"
    lookup = "SELECT name FROM public.tickers WHERE symbol = %s AND exchange = %s"
    key = (marker, "TEST")

    for role in ("reader", "writer"):
        with connect(role, local=local) as conn:
            with conn.transaction(force_rollback=True):
                identity = conn.execute("SELECT current_database(), current_user").fetchone()
                if identity != (database, f"phoenix_{role}"):
                    raise AssertionError("Unexpected database or role")
                if not local and not conn.pgconn.ssl_in_use:
                    raise AssertionError("Expected TLS")
                if conn.execute("SELECT has_schema_privilege('public', 'CREATE')").fetchone()[0]:
                    raise AssertionError("Unexpected schema creation privilege")
                for table in ("tickers", "articles", "article_tickers"):
                    for action in ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE"):
                        allowed = conn.execute(
                            "SELECT has_table_privilege(%s, %s)", (f"public.{table}", action)
                        ).fetchone()[0]
                        expected = action == "SELECT" or (
                            role == "writer" and action in ("INSERT", "UPDATE")
                        )
                        if allowed != expected:
                            raise AssertionError(f"Unexpected {role} {table} {action} grant")

                conn.execute(lookup, key).fetchone()
                expect_denied(conn, "DELETE FROM public.tickers WHERE false")
                if role == "reader":
                    expect_denied(conn, "INSERT INTO public.tickers (symbol) SELECT 'x' WHERE false")
                    expect_denied(conn, "UPDATE public.tickers SET is_active = false WHERE false")
                else:
                    conn.execute(
                        "INSERT INTO public.tickers (symbol, name, asset_type, exchange) "
                        "VALUES (%s, %s, %s, %s)",
                        (marker, "Temporary fixture", "stock", "TEST"),
                    )
                    if conn.execute(lookup, key).fetchone() != ("Temporary fixture",):
                        raise AssertionError("Writer could not read the temporary ticker")
            if conn.execute(lookup, key).fetchone() is not None:
                raise AssertionError("Temporary ticker persisted")
            print(f"PASS: {database} {role} permissions and lookup")
    print("PASS: writer insert, read and rollback")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supabase", action="store_true", help="Check remote roles explicitly")
    args = parser.parse_args()
    try:
        check_access(local=not args.supabase)
    except psycopg.Error as error:
        raise SystemExit(f"Database check failed: {type(error).__name__} {error.sqlstate}") from None
