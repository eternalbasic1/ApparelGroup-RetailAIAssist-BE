"""
data_service.py
Handles all data loading and analysis using pandas.
Provides structured results for the AI to interpret.
"""

import pandas as pd
import os
from typing import Dict, Any

# --- Data Loading ---

DATA_DIR = os.path.join(os.path.dirname(__file__), "sample_data")

def load_sales() -> pd.DataFrame:
    """Load the sales CSV into a DataFrame."""
    path = os.path.join(DATA_DIR, "sales.csv")
    df = pd.read_csv(path)
    df["sales_diff"] = df["sales_today"] - df["sales_yesterday"]
    df["sales_diff_pct"] = ((df["sales_diff"] / df["sales_yesterday"]) * 100).round(1)
    return df

def load_inventory() -> pd.DataFrame:
    """Load the inventory CSV into a DataFrame."""
    path = os.path.join(DATA_DIR, "inventory.csv")
    df = pd.read_csv(path)
    df["needs_restock"] = df["stock"] <= df["reorder_level"]
    return df

# --- Analysis Functions ---

def get_total_sales() -> Dict[str, Any]:
    """Return total sales today vs yesterday across all stores."""
    df = load_sales()
    total_today = int(df["sales_today"].sum())
    total_yesterday = int(df["sales_yesterday"].sum())
    diff = total_today - total_yesterday
    diff_pct = round((diff / total_yesterday) * 100, 1)

    store_breakdown = df[["store", "brand", "sales_today", "sales_yesterday"]].to_dict(orient="records")

    return {
        "total_sales_today": total_today,
        "total_sales_yesterday": total_yesterday,
        "difference": diff,
        "difference_pct": diff_pct,
        "store_breakdown": store_breakdown,
    }


def compare_sales() -> Dict[str, Any]:
    """Compare today vs yesterday sales per store with % change."""
    df = load_sales()
    records = df[["store", "brand", "city", "sales_today", "sales_yesterday", "sales_diff", "sales_diff_pct"]].to_dict(orient="records")
    return {
        "comparison": records,
        "total_today": int(df["sales_today"].sum()),
        "total_yesterday": int(df["sales_yesterday"].sum()),
    }


def get_low_performing_store() -> Dict[str, Any]:
    """Find the store with the biggest percentage drop in sales."""
    df = load_sales()
    # Sort ascending by % diff — worst at top
    df_sorted = df.sort_values("sales_diff_pct")
    worst = df_sorted.iloc[0]

    # Collect all stores with drops
    drops = df[df["sales_diff_pct"] < 0].sort_values("sales_diff_pct")
    drop_list = drops[["store", "brand", "city", "sales_today", "sales_yesterday", "sales_diff_pct"]].to_dict(orient="records")

    # Flag alert: >30% drop
    alert = bool(worst["sales_diff_pct"] < -30)

    return {
        "worst_store": worst["store"],
        "brand": worst["brand"],
        "city": worst["city"],
        "sales_today": int(worst["sales_today"]),
        "sales_yesterday": int(worst["sales_yesterday"]),
        "drop_pct": worst["sales_diff_pct"],
        "alert": alert,
        "all_drops": drop_list,
    }


def get_low_inventory_products() -> Dict[str, Any]:
    """Find products at or below reorder level."""
    df = load_inventory()
    low = df[df["needs_restock"] == True].sort_values("stock")
    critical = low[low["stock"] <= 3]  # critically low

    return {
        "low_inventory_items": low[["store", "product", "stock", "reorder_level"]].to_dict(orient="records"),
        "critical_items": critical[["store", "product", "stock"]].to_dict(orient="records"),
        "total_low_count": int(len(low)),
    }


def get_top_store() -> Dict[str, Any]:
    """Find the top performing store by sales today and by growth."""
    df = load_sales()
    top_by_sales = df.sort_values("sales_today", ascending=False).iloc[0]
    top_by_growth = df.sort_values("sales_diff_pct", ascending=False).iloc[0]
    top_5 = df.sort_values("sales_today", ascending=False).head(5)

    return {
        "top_by_revenue": {
            "store": top_by_sales["store"],
            "brand": top_by_sales["brand"],
            "sales_today": int(top_by_sales["sales_today"]),
            "sales_yesterday": int(top_by_sales["sales_yesterday"]),
        },
        "top_by_growth": {
            "store": top_by_growth["store"],
            "brand": top_by_growth["brand"],
            "growth_pct": top_by_growth["sales_diff_pct"],
            "sales_today": int(top_by_growth["sales_today"]),
        },
        "top_5_stores": top_5[["store", "brand", "city", "sales_today", "sales_diff_pct"]].to_dict(orient="records"),
    }


def get_dashboard_summary() -> Dict[str, Any]:
    """Return a full summary for the executive dashboard."""
    sales = get_total_sales()
    top = get_top_store()
    low_inv = get_low_inventory_products()
    worst = get_low_performing_store()

    return {
        "total_sales_today": sales["total_sales_today"],
        "total_sales_yesterday": sales["total_sales_yesterday"],
        "sales_diff_pct": sales["difference_pct"],
        "top_store": top["top_by_revenue"]["store"],
        "top_store_sales": top["top_by_revenue"]["sales_today"],
        "low_inventory_count": low_inv["total_low_count"],
        "critical_items": low_inv["critical_items"],
        "worst_store": worst["worst_store"],
        "worst_store_drop": worst["drop_pct"],
        "alerts": [
            f"⚠️ Sales dropped {abs(worst['drop_pct'])}% at {worst['worst_store']}"
        ] if worst["alert"] else [],
    }


def route_intent(message: str) -> Dict[str, Any]:
    """
    Simple keyword-based intent router.
    Maps user questions to the right data function.
    Returns structured data + the detected intent label.
    """
    msg = message.lower()

    if any(k in msg for k in ["top", "best", "highest", "leading", "performing well"]):
        return {"intent": "top_store", "data": get_top_store()}

    if any(k in msg for k in ["poor", "worst", "bad", "low performing", "drop", "dropped", "decline"]):
        return {"intent": "low_performing", "data": get_low_performing_store()}

    if any(k in msg for k in ["inventory", "stock", "restock", "out of stock", "low stock", "shortage"]):
        return {"intent": "inventory", "data": get_low_inventory_products()}

    if any(k in msg for k in ["compare", "vs", "versus", "yesterday", "difference", "change"]):
        return {"intent": "comparison", "data": compare_sales()}

    if any(k in msg for k in ["total", "today", "sales", "revenue", "overall", "summary", "dashboard"]):
        return {"intent": "total_sales", "data": get_total_sales()}

    # Default: full summary
    return {"intent": "summary", "data": get_dashboard_summary()}
