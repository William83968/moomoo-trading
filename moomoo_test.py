from moomoo import *
import math


def has_us_market_auth(value) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, set)):
        return any(has_us_market_auth(v) for v in value)
    return "US" in str(value).upper()

# === 1. Market Data (Quote Context) ===
quote_ctx = OpenQuoteContext(host='127.0.0.1', port=11111)
ret, data = quote_ctx.get_market_snapshot(['US.SPY'])
print("Market Snapshot:", ret)
print(data[["code", "last_price"]] if ret ==
      RET_OK and "last_price" in data.columns else data.head(1))

if ret != RET_OK or data is None or data.empty:
    raise RuntimeError(
        f"Failed to fetch snapshot for US.SPY: ret={ret}, data={data}")

# Resolve a valid positive limit price from snapshot
price_col = None
for col in ("last_price", "nominal_price", "open_price", "prev_close_price"):
    if col in data.columns:
        price_col = col
        break
if price_col is None:
    raise RuntimeError(
        f"No usable price column found in snapshot columns: {list(data.columns)}")

raw_price = float(data.iloc[0][price_col])
if not math.isfinite(raw_price) or raw_price <= 0:
    raise RuntimeError(f"Invalid market price from {price_col}: {raw_price}")

# Slight buffer to improve fill probability in SIMULATE.
limit_price = round(raw_price * 1.001, 2)
if limit_price <= 0:
    raise RuntimeError(f"Computed non-positive limit price: {limit_price}")

print(f"Using limit buy price {limit_price} (from {price_col}={raw_price})")
quote_ctx.close()

# === 2. Trading Context (Paper Trading) ===
trd_ctx = OpenSecTradeContext(
    filter_trdmarket=TrdMarket.US,
    host='127.0.0.1',
    port=11111
)
ret, acc_list = trd_ctx.get_acc_list()
if ret != RET_OK or acc_list is None or acc_list.empty:
    raise RuntimeError(f"get_acc_list failed: ret={ret}, data={acc_list}")
selected = None
for _, row in acc_list.iterrows():
    if str(row.get("trd_env", "")).upper() == "SIMULATE" and has_us_market_auth(row.get("trdmarket_auth")):
        selected = row
        break
if selected is None:
    raise RuntimeError(f"No US SIMULATE account found. acc_list={acc_list}")
selected_acc_id = int(selected["acc_id"])
print(
    f"Selected US SIMULATE acc_id={selected_acc_id}, auth={selected.get('trdmarket_auth')}")

# Place a tiny test order in paper mode
ret, data = trd_ctx.place_order(
    price=limit_price,          # use explicit positive limit price
    qty=1,
    code="US.SPY",
    trd_side=TrdSide.BUY,
    trd_env=TrdEnv.SIMULATE,    # IMPORTANT: Paper trading
    order_type=OrderType.NORMAL,
    acc_id=selected_acc_id,
)
print("Order Result:", ret)
print(data)

# Check your positions (this will show in dashboard)
ret, positions = trd_ctx.position_list_query(
    trd_env=TrdEnv.SIMULATE, acc_id=selected_acc_id)
print("Position Query Result:", ret)
print("Current Positions:", positions)

trd_ctx.close()
