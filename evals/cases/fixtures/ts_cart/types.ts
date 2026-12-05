export interface CartItem {
  sku: string;
  name: string;
  unitPriceCents: number;
  quantity: number;
}

export type DiscountCode = "SPRING10" | "VIP25";
