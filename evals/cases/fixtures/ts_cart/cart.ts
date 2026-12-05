import { CartItem, DiscountCode } from "./types";

const DISCOUNT_PERCENT: Record<DiscountCode, number> = {
  SPRING10: 10,
  VIP25: 25,
};

export class Cart {
  private items: CartItem[] = [];

  add(item: CartItem): void {
    if (item.quantity <= 0) {
      throw new Error("quantity must be positive");
    }
    this.items.push(item);
  }

  subtotalCents(): number {
    return this.items.reduce((sum, i) => sum + i.unitPriceCents * i.quantity, 0);
  }

  totalCents(code?: DiscountCode): number {
    const subtotal = this.subtotalCents();
    if (!code) {
      return subtotal;
    }
    const discount = subtotal * DISCOUNT_PERCENT[code];
    return Math.max(0, Math.round(subtotal - discount));
  }
}
