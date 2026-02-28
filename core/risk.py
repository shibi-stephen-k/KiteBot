def pct_levels(entry: float, side: str, sl_pct: float, tgt_pct: float):
    if side == 'LONG':
        sl = entry * (1 - sl_pct/100)
        tgt = entry * (1 + tgt_pct/100)
    else:
        sl = entry * (1 + sl_pct/100)
        tgt = entry * (1 - tgt_pct/100)
    return round(sl, 2), round(tgt, 2)
