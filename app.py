from __future__ import annotations

import sys
import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_file


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from predict import OUTPUT_PATH, SUBSTITUTION_CATALOG_PATH
from substitute_recommender import load_substitution_catalog_html
from synthetic_data import (
    SYNTHETIC_DEMAND_FILE,
    SYNTHETIC_INVENTORY_FILE,
    SYNTHETIC_ORDERS_FILE,
    ensure_synthetic_datasets,
    generate_synthetic_datasets,
    load_synthetic_signals,
)


app = Flask(__name__)


RAW_DIR = ROOT / "data" / "raw"
SYNTHETIC_DATA_DIR = ROOT / "data" / "synthetic"
PREDICTIONS_PATH = ROOT / OUTPUT_PATH
CATALOG_FILE = SUBSTITUTION_CATALOG_PATH


@app.get("/")
def dashboard():
    return send_file(ROOT / "order_rescue_dashboard.html")


@app.get("/api/status")
def status():
    synthetic_files = [
        SYNTHETIC_DATA_DIR / SYNTHETIC_INVENTORY_FILE,
        SYNTHETIC_DATA_DIR / SYNTHETIC_ORDERS_FILE,
        SYNTHETIC_DATA_DIR / SYNTHETIC_DEMAND_FILE,
    ]
    return jsonify(
        {
            "ready": CATALOG_FILE.exists(),
            "sourceMode": "catalogo_sustituciones + pedidos/inventario/demanda sinteticos",
            "missingRawFiles": [] if CATALOG_FILE.exists() else [str(CATALOG_FILE)],
            "modelExists": False,
            "predictionsExists": PREDICTIONS_PATH.exists(),
            "metricsExists": False,
            "syntheticDataExists": all(path.exists() for path in synthetic_files),
            "syntheticDataPath": str(SYNTHETIC_DATA_DIR),
            "rawDir": str(CATALOG_FILE),
            "predictionsPath": str(PREDICTIONS_PATH),
            "modelPath": "",
        }
    )


@app.post("/api/train")
def train_endpoint():
    synthetic_paths = generate_synthetic_datasets(CATALOG_FILE, SYNTHETIC_DATA_DIR)
    output = _catalog_only_predictions()
    _save_predictions(output)
    return jsonify(
        {
            "ok": True,
            "metrics": [
                {
                    "Model": "CatalogOnlyRules",
                    "Rows": len(output),
                    "Source": str(CATALOG_FILE),
                    "Note": "Se generaron datasets sinteticos de pedidos, inventario y demanda para enriquecer el scoring predictivo.",
                }
            ],
            "syntheticFiles": {key: str(path) for key, path in synthetic_paths.items()},
            "preview": _preview_predictions(output),
        }
    )


@app.post("/api/predict")
def predict_endpoint():
    try:
        ensure_synthetic_datasets(CATALOG_FILE, SYNTHETIC_DATA_DIR)
        output = _catalog_only_predictions()
        _save_predictions(output)
        return jsonify({"ok": True, "rows": len(output), "preview": _preview_predictions(output)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.get("/api/predictions")
def predictions_endpoint():
    if not PREDICTIONS_PATH.exists():
        return jsonify({"ok": True, "rows": 0, "preview": []})
    output = pd.read_csv(PREDICTIONS_PATH)
    return jsonify({"ok": True, "rows": len(output), "preview": _preview_predictions(output)})


@app.get("/api/warehouse-summary")
def warehouse_summary_endpoint():
    if not PREDICTIONS_PATH.exists():
        return jsonify({"ok": True, "semaphore": [], "topProducts": []})
    output = pd.read_csv(PREDICTIONS_PATH)
    return jsonify({"ok": True, **_warehouse_summary(output)})


@app.post("/api/evaluate-order")
def evaluate_order_endpoint():
    try:
        payload = _request_payload()
        raw_lines = payload.get("lines", [])
        raw_inventory = payload.get("inventory", [])
        catalog = load_substitution_catalog_html(CATALOG_FILE)
        if catalog.empty:
            return jsonify({"ok": False, "error": "No se pudo leer catalogo_sustituciones.html."}), 400
        ensure_synthetic_datasets(CATALOG_FILE, SYNTHETIC_DATA_DIR)
        output = _evaluate_order_lines(raw_lines, catalog, raw_inventory)
        return jsonify({"ok": True, "rows": len(output), "lines": _records(output), **_warehouse_summary(output)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.get("/api/metrics")
def metrics_endpoint():
    return jsonify(
        {
            "ok": True,
            "metrics": [
                {
                    "Model": "CatalogOnlyRules",
                    "Source": str(CATALOG_FILE),
                    "Explanation": "Riesgo calculado con pedido entrante, inventario real o sintetico, demanda sintetica y frecuencia historica del catalogo.",
                }
            ],
        }
    )


@app.post("/api/generate-synthetic")
def generate_synthetic_endpoint():
    try:
        paths = generate_synthetic_datasets(CATALOG_FILE, SYNTHETIC_DATA_DIR)
        return jsonify({"ok": True, "files": {key: str(path) for key, path in paths.items()}})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.get("/download/substitution_predictions.csv")
def download_predictions():
    if not PREDICTIONS_PATH.exists():
        return jsonify({"ok": False, "error": "Aun no existe outputs/substitution_predictions.csv."}), 404
    return send_file(PREDICTIONS_PATH, as_attachment=True, download_name="substitution_predictions.csv")


def _preview_predictions(output: pd.DataFrame) -> list[dict]:
    preview_columns = [
        "OrderId",
        "OrderDetailId",
        "ProductName",
        "Category",
        "StoreId",
        "CEDIS",
        "Quantity",
        "SubstitutionProbability",
        "RiskLevel",
        "MainRiskReason",
        "RecommendedSubstitute1",
        "RecommendedSubstitute2",
        "RecommendedSubstitute3",
        "SubstituteMatchType",
        "MatchedCatalogProductName",
        "SubstituteConfidence",
        "StockAvailable",
        "ProjectedShortage",
        "ReorderPoint",
        "LeadTimeDays",
        "InboundQty",
        "ProjectedDemand7d",
        "SyntheticDataUsed",
        "DemandSignal",
    ]
    existing_columns = [column for column in preview_columns if column in output.columns]
    preview = output[existing_columns].head(25).astype(object)
    preview = preview.where(pd.notna(preview), None)
    return preview.to_dict(orient="records")


def _warehouse_summary(output: pd.DataFrame) -> dict:
    frame = output.copy()
    if frame.empty or "RiskLevel" not in frame.columns:
        return {
            "semaphore": [
                {"riskLevel": "Alto", "signal": "Rojo", "action": "Intervenir primero", "lines": 0, "uniqueProducts": 0, "units": 0, "avgProbability": 0},
                {"riskLevel": "Medio", "signal": "Amarillo", "action": "Preparar sustituto", "lines": 0, "uniqueProducts": 0, "units": 0, "avgProbability": 0},
                {"riskLevel": "Bajo", "signal": "Verde", "action": "Monitorear", "lines": 0, "uniqueProducts": 0, "units": 0, "avgProbability": 0},
            ],
            "topProducts": [],
        }
    if "Quantity" not in frame.columns:
        frame["Quantity"] = 0
    if "SubstitutionProbability" not in frame.columns:
        frame["SubstitutionProbability"] = 0
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce").fillna(0)
    frame["SubstitutionProbability"] = pd.to_numeric(frame["SubstitutionProbability"], errors="coerce").fillna(0)

    labels = [
        ("Alto", "Rojo", "Intervenir primero"),
        ("Medio", "Amarillo", "Preparar sustituto"),
        ("Bajo", "Verde", "Monitorear"),
    ]
    semaphore = []
    for risk_level, signal, action in labels:
        subset = frame[frame["RiskLevel"] == risk_level]
        semaphore.append(
            {
                "riskLevel": risk_level,
                "signal": signal,
                "action": action,
                "lines": int(len(subset)),
                "uniqueProducts": int(subset["ProductName"].nunique()) if "ProductName" in subset else 0,
                "units": int(subset["Quantity"].sum()),
                "avgProbability": round(float(subset["SubstitutionProbability"].mean()), 4) if len(subset) else 0,
            }
        )

    risk_subset = frame[frame["RiskLevel"].isin(["Alto", "Medio"])]
    if risk_subset.empty:
        top_products = []
    else:
        top_products = (
            risk_subset.groupby(["ProductName", "CEDIS", "RiskLevel"], dropna=False)
            .agg(
                lines=("OrderDetailId", "count"),
                units=("Quantity", "sum"),
                maxProbability=("SubstitutionProbability", "max"),
                firstSubstitute=("RecommendedSubstitute1", "first"),
            )
            .reset_index()
            .sort_values(["RiskLevel", "units", "maxProbability"], ascending=[True, False, False])
            .head(12)
        )
        top_products["units"] = top_products["units"].astype(int)
        top_products["maxProbability"] = top_products["maxProbability"].round(4)
        top_products = top_products.where(pd.notna(top_products), None).to_dict(orient="records")

    return {"semaphore": semaphore, "topProducts": top_products}


def _catalog_only_predictions() -> pd.DataFrame:
    catalog = load_substitution_catalog_html(CATALOG_FILE)
    if catalog.empty:
        return pd.DataFrame()

    grouped = (
        catalog.groupby("CatalogProductName", as_index=False)
        .agg(
            TotalSubstitutionCount=("SubstituteCount", "sum"),
            SubstituteOptions=("SubstituteName", "nunique"),
        )
        .sort_values("TotalSubstitutionCount", ascending=False)
        .reset_index(drop=True)
    )
    max_count = max(float(grouped["TotalSubstitutionCount"].max()), 1.0)
    q80 = grouped["TotalSubstitutionCount"].quantile(0.80)
    q50 = grouped["TotalSubstitutionCount"].quantile(0.50)

    rows = []
    for index, item in grouped.iterrows():
        product_name = item["CatalogProductName"]
        substitutes = (
            catalog[catalog["CatalogProductName"] == product_name]
            .sort_values(["SubstituteCount", "SubstituteRank"], ascending=[False, True])
            .drop_duplicates("SubstituteName")
            .head(3)
            .to_dict(orient="records")
        )
        total_count = int(item["TotalSubstitutionCount"])
        risk_score = round(total_count / max_count, 4)
        if total_count >= q80:
            risk_level = "Alto"
        elif total_count >= q50:
            risk_level = "Medio"
        else:
            risk_level = "Bajo"

        row = {
            "OrderId": f"CAT-{index + 1:04d}",
            "OrderDetailId": f"CAT-LINE-{index + 1:04d}",
            "ProductId": f"CAT-PROD-{index + 1:04d}",
            "ProductName": product_name,
            "Category": "Catalogo de sustituciones",
            "StoreId": "Catalogo",
            "CEDIS": "Catalogo",
            "Quantity": total_count,
            "SubstitutionProbability": risk_score,
            "RiskLevel": risk_level,
            "MainRiskReason": f"{total_count:,} sustituciones historicas · {int(item['SubstituteOptions'])} opciones en catalogo",
            "SubstituteMatchType": "ExactMatch",
            "MatchedCatalogProductName": product_name,
            "SubstituteConfidence": 1.0,
            "TotalSubstitutionCount": total_count,
            "SubstituteOptions": int(item["SubstituteOptions"]),
            "CreatedAt": pd.Timestamp.utcnow().isoformat(),
        }
        for substitute_index in range(3):
            key = f"RecommendedSubstitute{substitute_index + 1}"
            row[key] = substitutes[substitute_index]["SubstituteName"] if substitute_index < len(substitutes) else ""
        rows.append(row)

    return pd.DataFrame(rows)


def _evaluate_order_lines(raw_lines: list, catalog: pd.DataFrame, raw_inventory: list | str | None = None) -> pd.DataFrame:
    if isinstance(raw_lines, str):
        raw_lines = [{"productName": line.strip(), "quantity": 1} for line in raw_lines.splitlines() if line.strip()]
    grouped = _catalog_risk_stats(catalog)
    max_count = max(float(grouped["TotalSubstitutionCount"].max()), 1.0)
    q80 = grouped["TotalSubstitutionCount"].quantile(0.80)
    q50 = grouped["TotalSubstitutionCount"].quantile(0.50)
    stats = grouped.set_index("CatalogProductName").to_dict(orient="index")
    inventory = _inventory_lookup(raw_inventory or [], catalog)
    synthetic_inventory_used = not bool(inventory)
    synthetic_signals = load_synthetic_signals(CATALOG_FILE, SYNTHETIC_DATA_DIR)
    synthetic_inventory = synthetic_signals.get("inventory", {})
    synthetic_demand = synthetic_signals.get("demand", {})

    rows = []
    for index, raw_line in enumerate(raw_lines, start=1):
        if isinstance(raw_line, str):
            product_name = raw_line.strip()
            quantity = 1
        else:
            product_name = str(raw_line.get("productName", "")).strip()
            quantity = int(raw_line.get("quantity") or 1)
        if not product_name:
            continue

        recommendation = _recommend_from_catalog(product_name, catalog)
        matched = recommendation["matched_catalog_product_name"]
        product_stats = stats.get(matched, {"TotalSubstitutionCount": 0, "SubstituteOptions": 0})
        total_count = int(product_stats["TotalSubstitutionCount"])
        synthetic_product_inventory = synthetic_inventory.get(matched, {})
        synthetic_product_demand = synthetic_demand.get(matched, {})
        if synthetic_inventory_used:
            inventory[matched] = int(
                synthetic_product_inventory.get(
                    "StockAvailable",
                    _synthetic_stock_for_product(total_count, int(product_stats["SubstituteOptions"])),
                )
            )
        stock_available = inventory.get(matched)
        reorder_point = _safe_float(synthetic_product_inventory.get("ReorderPoint"), 0)
        lead_time_days = _safe_float(synthetic_product_inventory.get("LeadTimeDays"), 1)
        inbound_qty = _safe_float(synthetic_product_inventory.get("InboundQty"), 0)
        avg_daily_demand = _safe_float(synthetic_product_demand.get("AvgDailyDemand"), synthetic_product_inventory.get("AvgDailyDemand", 0))
        projected_demand_7d = _safe_float(
            synthetic_product_demand.get("ProjectedDemand7d"),
            synthetic_product_inventory.get("ProjectedDemand7d", avg_daily_demand * 7),
        )
        lead_time_demand = max(0.0, avg_daily_demand * max(lead_time_days, 1))
        shortage = None if stock_available is None else max(quantity - stock_available, 0)
        projected_shortage = (
            None
            if stock_available is None
            else max(int(round(quantity + lead_time_demand - stock_available - inbound_qty)), 0)
        )
        base_score = total_count / max_count
        quantity_pressure = min(quantity / 24, 1.0)
        option_scarcity = 1 - min(int(product_stats["SubstituteOptions"]) / 12, 1.0)
        stock_pressure = 0.55 if stock_available is None else min(max(quantity - stock_available, 0) / max(quantity, 1), 1.0)
        reorder_pressure = 0 if stock_available is None or reorder_point <= 0 else min(max(reorder_point - stock_available, 0) / reorder_point, 1.0)
        lead_time_pressure = (
            0
            if stock_available is None
            else min(max(quantity + lead_time_demand - stock_available - inbound_qty, 0) / max(quantity + lead_time_demand, 1), 1.0)
        )
        score = round(
            min(
                (lead_time_pressure * 0.34)
                + (stock_pressure * 0.26)
                + (reorder_pressure * 0.16)
                + (base_score * 0.14)
                + (quantity_pressure * 0.06)
                + (option_scarcity * 0.04),
                1.0,
            ),
            4,
        )
        if synthetic_inventory_used:
            demand_signal = f"Inventario sintético: {stock_available} unidades · demanda 7d {int(round(projected_demand_7d))}"
        elif stock_available is None:
            demand_signal = "Inventario no encontrado"
        elif shortage and shortage > 0:
            demand_signal = f"Faltan {shortage} unidades"
        elif projected_shortage and projected_shortage > 0:
            demand_signal = f"Stock alcanza pedido, pero faltarán {projected_shortage} por demanda proyectada"
        else:
            demand_signal = "Inventario suficiente"

        if stock_available is None or (projected_shortage is not None and projected_shortage > 0) or total_count >= q80 or score >= 0.32:
            risk_level = "Alto"
        elif total_count >= q50 or score >= 0.16:
            risk_level = "Medio"
        else:
            risk_level = "Bajo"

        row = {
            "OrderId": "ORDER-LIVE",
            "OrderDetailId": f"ORDER-LINE-{index:03d}",
            "ProductId": f"ORDER-PROD-{index:03d}",
            "ProductName": product_name,
            "Category": "Orden entrante",
            "StoreId": "Orden",
            "CEDIS": "Orden",
            "Quantity": quantity,
            "SubstitutionProbability": score,
            "RiskLevel": risk_level,
            "MainRiskReason": (
                f"Match contra {matched} · {total_count:,} sustituciones historicas · "
                f"{quantity} unidades pedidas · inventario {stock_available if stock_available is not None else 'no encontrado'}"
                f"{' (sintético)' if synthetic_inventory_used else ''} · demanda lead time {lead_time_demand:.1f}"
            ),
            "SubstituteMatchType": recommendation["match_type"],
            "MatchedCatalogProductName": matched,
            "SubstituteConfidence": recommendation["confidence"],
            "TotalSubstitutionCount": total_count,
            "SubstituteOptions": int(product_stats["SubstituteOptions"]),
            "StockAvailable": stock_available,
            "ProjectedShortage": projected_shortage if projected_shortage is not None else shortage,
            "ReorderPoint": int(round(reorder_point)) if reorder_point else 0,
            "LeadTimeDays": int(round(lead_time_days)) if lead_time_days else 1,
            "InboundQty": int(round(inbound_qty)) if inbound_qty else 0,
            "ProjectedDemand7d": int(round(projected_demand_7d)) if projected_demand_7d else 0,
            "SyntheticDataUsed": synthetic_inventory_used,
            "DemandSignal": demand_signal,
            "CreatedAt": pd.Timestamp.utcnow().isoformat(),
        }
        for substitute_index in range(3):
            key = f"RecommendedSubstitute{substitute_index + 1}"
            substitutes = recommendation["substitutes"]
            row[key] = substitutes[substitute_index]["SubstituteName"] if substitute_index < len(substitutes) else ""
        rows.append(row)

    return pd.DataFrame(rows)


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _inventory_lookup(raw_inventory: list | str, catalog: pd.DataFrame) -> dict[str, int]:
    if isinstance(raw_inventory, str):
        raw_inventory = [{"productName": line.strip(), "stock": 0} for line in raw_inventory.splitlines() if line.strip()]

    lookup: dict[str, int] = {}
    for item in raw_inventory:
        if isinstance(item, str):
            parts = item.split(",")
            product_name = parts[0].strip()
            stock = int(float(parts[1].strip())) if len(parts) > 1 and parts[1].strip() else 0
        else:
            product_name = str(item.get("productName", "")).strip()
            stock = int(float(item.get("stock") or item.get("quantity") or 0))
        if not product_name:
            continue
        recommendation = _recommend_from_catalog(product_name, catalog)
        matched = recommendation["matched_catalog_product_name"]
        lookup[matched] = stock
    return lookup


def _synthetic_stock_for_product(total_substitution_count: int, substitute_options: int) -> int:
    if total_substitution_count >= 100:
        return 4
    if total_substitution_count >= 50:
        return 8
    if substitute_options <= 2:
        return 10
    return 18


def _request_payload() -> dict:
    payload = request.get_json(silent=True)
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            payload = {"lines": payload}
    if isinstance(payload, dict):
        return payload

    raw_text = request.get_data(as_text=True).strip()
    if raw_text:
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                return {"lines": parsed}
        except json.JSONDecodeError:
            return {"lines": raw_text}

    if request.form:
        return {"lines": request.form.get("lines", "")}

    return {"lines": []}


def _catalog_risk_stats(catalog: pd.DataFrame) -> pd.DataFrame:
    return (
        catalog.groupby("CatalogProductName", as_index=False)
        .agg(
            TotalSubstitutionCount=("SubstituteCount", "sum"),
            SubstituteOptions=("SubstituteName", "nunique"),
        )
        .sort_values("TotalSubstitutionCount", ascending=False)
        .reset_index(drop=True)
    )


def _recommend_from_catalog(product_name: str, catalog: pd.DataFrame) -> dict:
    from substitute_recommender import recommend_substitutes

    return recommend_substitutes(product_name, catalog, top_n=3)


def _records(output: pd.DataFrame) -> list[dict]:
    if output.empty:
        return []
    data = output.astype(object).where(pd.notna(output), None)
    return data.to_dict(orient="records")


def _save_predictions(output: pd.DataFrame) -> None:
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(PREDICTIONS_PATH, index=False)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
