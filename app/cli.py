"""Command line: bootstrap a tenant, add users, bulk-ingest a folder.

  python -m app.cli init --tenant acme --admin alice
  python -m app.cli add-user --tenant acme --name bob --groups finance,hr
  python -m app.cli ingest --tenant acme --admin-name alice --dir ./docs --groups ""
"""
import argparse
import sys
from pathlib import Path

from .models import UserCtx
from .service import Services


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init")
    init.add_argument("--tenant", required=True)
    init.add_argument("--admin", required=True)
    add = sub.add_parser("add-user")
    add.add_argument("--tenant", required=True)
    add.add_argument("--name", required=True)
    add.add_argument("--groups", default="")
    add.add_argument("--admin", action="store_true")
    ing = sub.add_parser("ingest")
    ing.add_argument("--tenant", required=True)
    ing.add_argument("--dir", required=True)
    ing.add_argument("--groups", default="")
    args = parser.parse_args(argv)

    services = Services()
    tenant_id = services.store.create_tenant(args.tenant)
    if args.cmd == "init":
        _, key = services.store.create_user(tenant_id, args.admin, (), True)
        print(f"tenant '{args.tenant}' ready. Admin API key (shown once):\n{key}")
    elif args.cmd == "add-user":
        _, key = services.store.create_user(tenant_id, args.name, args.groups.split(","), args.admin)
        print(f"API key for {args.name} (shown once):\n{key}")
    else:
        admin = UserCtx(0, tenant_id, (), True, "cli")
        for path in sorted(Path(args.dir).iterdir()):
            if path.suffix.lower() in {".pdf", ".docx", ".xlsx", ".txt", ".md"}:
                try:
                    print(services.ingest_file(admin, path.name, path.read_bytes(), args.groups.split(",")))
                except Exception as error:
                    print(f"skipped {path.name}: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
