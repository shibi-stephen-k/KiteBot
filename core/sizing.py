def affordable_lots(budget: float, ltp: float, lot_size: int, slippage_pct: float = 0.10) -> int:
    """
    Compute how many lots you can buy so that the total cost is <= budget.
    We also consider slippage (extra cushion).
    """
    if ltp <= 0 or lot_size <= 0:
        return 0

    # Effective price with slippage cushion
    effective_price = ltp * (1 + slippage_pct / 100.0)
    cost_per_lot = effective_price * lot_size

    lots = int(budget // cost_per_lot)
    return lots
