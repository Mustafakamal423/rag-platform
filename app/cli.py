"""Command line: bootstrap a tenant, add users, bulk-ingest a folder.

  python -m app.cli init --tenant acme --admin alice
  python -m app.cli add-user --tenant acme --name bob --groups finance,hr
  python -m app.cli ingest --tenant acme --dir ./docs --groups ""
  python -m app.cli list-users --tenant acme          (also: remove-user --id 3, new-key --id 3)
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
    for name in ("list-users", "remove-user", "new-key"):
        command = sub.add_parser(name)
        command.add_argument("--tenant", required=True)
        if name != "list-users":
            command.add_argument("--id", type=int, required=True)
    args = parser.parse_args(argv)

    services = Services()
    tenant_id = services.store.create_tenant(args.tenant)
    if args.cmd == "init":
        _, key = services.store.create_user(tenant_id, args.admin, (), True)
        print(f"tenant '{args.tenant}' ready. Admin API key (shown once):\n{key}")
    elif args.cmd == "add-user":
        _, key = services.store.create_user(tenant_id, args.name, args.groups.split(","), args.admin)
        print(f"API key for {args.name} (shown once):\n{key}")
    elif args.cmd == "list-users":
        for user in services.store.list_users(tenant_id):
            print(f"{user['id']:>4}  {user['name']:<20} {','.join(user['groups']) or '-'}"
                  f"{'  (admin)' if user['is_admin'] else ''}")
    elif args.cmd == "remove-user":
        print("removed" if services.store.remove_user(tenant_id, args.id) else "no such user")
    elif args.cmd == "new-key":
        key = services.store.new_key(tenant_id, args.id)
        print(f"new API key (shown once):\n{key}" if key else "no such user")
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
