"""Single-workspace principal context matching ATLAS-Enterprise-AI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    subject: str = "local-user"
    tenant: str = "default"
    groups: tuple[str, ...] = ("all",)
    admin: bool = True


def principal() -> Principal:
    return Principal()
