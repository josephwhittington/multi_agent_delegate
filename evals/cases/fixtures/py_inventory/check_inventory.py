# mypy: ignore-errors
"""Acceptance checks for inventory.py. Exit code 0 means every check passed."""

from __future__ import annotations

import sys

from inventory import Inventory, Item


def build() -> Inventory:
    inv = Inventory()
    for sku, qty in (("A1", 5), ("B2", 2), ("C3", 0), ("D4", 9)):
        inv.add(Item(sku=sku, name=sku.lower(), quantity=qty, unit_price_cents=100))
    return inv


def check_page() -> bool:
    inv = build()
    first = [i.sku for i in inv.page(1, 2)]
    second = [i.sku for i in inv.page(2, 2)]
    return first == ["A1", "B2"] and second == ["C3", "D4"]


def check_low_stock() -> bool:
    return build().low_stock(2) == ["B2", "C3"]


CHECKS = {"page": check_page, "low_stock": check_low_stock}


def main(argv: list[str]) -> int:
    names = argv or list(CHECKS)
    failed = [n for n in names if not CHECKS[n]()]
    for n in failed:
        print(f"FAILED: {n}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
