import os
import tomllib
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import psycopg

Role = Literal["reader", "writer"]
SETTINGS = Path(__file__).resolve().parents[3] / ".env.database.toml"


def connect(role: Role = "reader", *, local: bool = False) -> psycopg.Connection:
    if role not in ("reader", "writer"):
        raise ValueError("Expected reader or writer")

    if local:
        with SETTINGS.open("rb") as file:
            password = tomllib.load(file)["local"][role]
        return psycopg.connect(
            host="127.0.0.1", port=5433, dbname="phoenix_test",
            user=f"phoenix_{role}", password=password, connect_timeout=10,
        )

    prefix = f"SUPABASE_{role.upper()}"
    if "SUPABASE_DB_HOST" in os.environ:
        host = os.environ["SUPABASE_DB_HOST"]
        username = os.environ[f"{prefix}_USER"]
        password = os.environ[f"{prefix}_PASSWORD"]
        certificate = os.environ["SUPABASE_SSL_ROOT_CERT"]
    else:
        with SETTINGS.open("rb") as file:
            config = tomllib.load(file)["supabase"]
        host = config["host"]
        username = f"phoenix_{role}.{config['project_ref']}"
        password = config[role]
        certificate = config["sslrootcert"]

    if not username.startswith(f"phoenix_{role}."):
        raise ValueError(f"{prefix}_USER must be the matching pooler role")
    with ExitStack() as stack:
        if certificate.lstrip().startswith("-----BEGIN CERTIFICATE-----"):
            folder = stack.enter_context(TemporaryDirectory())
            path = Path(folder) / "root.crt"
            path.write_text(certificate.strip() + "\n", encoding="ascii")
            certificate = str(path)
        return psycopg.connect(
            host=host,
            port=5432,
            dbname="postgres",
            user=username,
            password=password,
            sslmode="verify-full",
            sslrootcert=certificate,
            connect_timeout=10,
        )
