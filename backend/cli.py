"""Local administrative CLI for user bootstrap and legacy agent assignment."""

from __future__ import annotations

import argparse
import getpass
import sys
from uuid import UUID

from backend.core.config import get_settings
from backend.core.database import SessionLocal
from backend.services.auth_service import (
    AuthServiceError,
    assign_legacy_agents_to_user,
    register_user,
)


def _cmd_create_user(args: argparse.Namespace) -> int:
    settings = get_settings()
    password = args.password
    if not password:
        password = getpass.getpass("Password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: Passwords do not match.", file=sys.stderr)
            return 1

    with SessionLocal() as db:
        try:
            user = register_user(
                db,
                email=args.email,
                display_name=args.name,
                password=password,
                settings=settings,
                is_admin=bool(args.admin),
                enforce_public_flag=False,
            )
        except AuthServiceError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(
        f"Created {'admin ' if user.is_admin else ''}user id={user.id} email={user.email}"
    )
    return 0


def _cmd_assign_legacy_agents(args: argparse.Namespace) -> int:
    try:
        target_id = UUID(args.user_id)
    except ValueError:
        print("Error: --user-id must be a valid UUID.", file=sys.stderr)
        return 1

    with SessionLocal() as db:
        try:
            count = assign_legacy_agents_to_user(db, target_user_id=target_id)
        except AuthServiceError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(f"Assigned {count} unowned legacy agent(s) to user {target_id}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="Voice AI Platform local administration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    create_user = sub.add_parser(
        "create-user",
        help="Bootstrap an administrator or initial user account locally.",
    )
    create_user.add_argument("--email", required=True, help="Account email address.")
    create_user.add_argument("--name", required=True, help="Display name.")
    create_user.add_argument(
        "--password",
        default=None,
        help="Password (omit to enter securely via prompt).",
    )
    create_user.add_argument(
        "--admin",
        action="store_true",
        help="Grant administrator flag to the created user.",
    )
    create_user.set_defaults(func=_cmd_create_user)

    assign_legacy = sub.add_parser(
        "assign-legacy-agents",
        help="Assign pre-Phase-4.8 unowned agents (owner_id IS NULL) to a user.",
    )
    assign_legacy.add_argument(
        "--user-id",
        required=True,
        help="Target owner user UUID.",
    )
    assign_legacy.set_defaults(func=_cmd_assign_legacy_agents)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
