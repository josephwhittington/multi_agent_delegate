"""Simple in-memory inventory with pagination (synthetic eval fixture)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    name: str
    quantity: int
    unit_price_cents: int


class Inventory:
    def __init__(self) -> None:
        self._items: dict[str, Item] = {}

    def add(self, item: Item) -> None:
        if item.quantity < 0:
            raise ValueError("quantity must be non-negative")
        self._items[item.sku] = item

    def remove(self, sku: str, quantity: int) -> None:
        item = self._items[sku]
        if quantity > item.quantity:
            raise ValueError("insufficient stock")
        item.quantity -= quantity

    def total_value_cents(self) -> int:
        return sum(i.quantity * i.unit_price_cents for i in self._items.values())

    def page(self, page: int, size: int) -> list[Item]:
        """Return the 1-based ``page`` of items sorted by SKU."""
        items = sorted(self._items.values(), key=lambda i: i.sku)
        start = page * size
        return items[start : start + size]

    def low_stock(self, threshold: int) -> list[str]:
        """Return SKUs whose quantity is at or below ``threshold``, sorted."""
        return sorted(i.sku for i in self._items.values() if i.quantity < threshold)
