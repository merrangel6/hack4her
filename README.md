# Order Rescue Predictivo

Modulo predictivo para anticipar lineas de pedido con alta probabilidad de sustitucion antes de que el cliente reciba el pedido sin aviso. El modelo predice riesgo; el motor de reglas recomienda sustitutos validos por catalogo.

## Problema

El dashboard existente diagnostica sustituciones historicas: pedidos analizados, SKUs afectados, CEDIS con mayor tasa y patrones por segmento. Este modulo convierte ese diagnostico en accion preventiva: estima la probabilidad de sustitucion por linea de pedido, clasifica el riesgo y recomienda sustitutos.

## Estructura

```text
data/
  raw/
  processed/
models/
outputs/
src/
  train_model.py
  predict.py
  feature_engineering.py
  substitute_recommender.py
  metrics_report.py
requirements.txt
README.md
```

## Datos Esperados

Coloca estos archivos en `data/raw/`:

- `orders.csv`
- `order_details.csv`
- `results.csv`
- `catalogo_productos.csv`

El pipeline busca columnas estandar como `OrderId`, `OrderDetailId`, `ProductId`, `Quantity`, `TotalAmount`, `ProductName`, `Category`, `Brand`, `StoreId`, `CEDIS` y `CreatedAt`. Tambien reconoce variantes comunes como `order_id`, `SKU`, `Cantidad`, `Categoria`, `FechaPedido`, etc. Si una columna falta, se crea una alternativa nula o derivada cuando sea posible.

## Instalacion

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Entrenar Modelo

```bash
python src/train_model.py
```

El entrenamiento:

- Carga los CSV desde `data/raw/`.
- Une `orders` con `order_details`.
- Une catalogo para enriquecer producto, categoria y marca.
- Crea `WasSubstituted` usando `results.csv`.
- Genera variables temporales, de pedido y tasas historicas.
- Compara `Decision Tree`, `Random Forest` y `XGBoost`.
- Evalua `Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC` y matriz de confusion.
- Guarda metricas en `outputs/model_metrics.csv` y `outputs/model_metrics.json`.
- Guarda el artefacto del modelo en `models/xgboost_order_rescue.pkl`.
- Guarda el dataset procesado en `data/processed/training_dataset.csv`.

## Generar Predicciones

```bash
python src/predict.py
```

Salida:

```text
outputs/substitution_predictions.csv
```

## Levantar Dashboard Integrado

Tambien puedes usar el dashboard con backend local:

```bash
python app.py
```

Abre:

```text
http://127.0.0.1:8000
```

La seccion `Order Rescue Predictivo` permite:

- Revisar si faltan archivos en `data/raw/`.
- Entrenar el modelo desde el boton `Entrenar modelo`.
- Generar `outputs/substitution_predictions.csv` desde el boton `Generar predicciones`.
- Descargar el CSV desde el dashboard.

Endpoints disponibles:

- `GET /api/status`
- `POST /api/train`
- `POST /api/predict`
- `GET /api/predictions`
- `GET /api/metrics`
- `GET /download/substitution_predictions.csv`

Columnas:

- `OrderId`
- `OrderDetailId`
- `ProductId`
- `ProductName`
- `Category`
- `StoreId`
- `CEDIS`
- `Quantity`
- `SubstitutionProbability`
- `RiskLevel`
- `MainRiskReason`
- `RecommendedSubstitute1`
- `RecommendedSubstitute2`
- `RecommendedSubstitute3`
- `CreatedAt`

## Niveles De Riesgo

- `Bajo`: probabilidad menor a `0.40`
- `Medio`: probabilidad mayor o igual a `0.40` y menor a `0.70`
- `Alto`: probabilidad mayor o igual a `0.70`

## Variables

Variables base:

- `Quantity`: unidades solicitadas en la linea.
- `TotalAmount`: importe de la linea, derivado con `Quantity * UnitPrice` si falta.
- `TotalLinesOrder`: cantidad de lineas en el pedido.
- `ProductId`, `ProductName`, `Category`, `Brand`: atributos del SKU.
- `StoreId`, `CEDIS`: origen operativo del pedido.
- `DayOfWeek`, `Month`, `Hour`: variables temporales derivadas de `CreatedAt`.

Variables historicas:

- `SKU_SubstitutionRate`: tasa historica de sustitucion del SKU.
- `Category_SubstitutionRate`: tasa historica por categoria.
- `Store_SubstitutionRate`: tasa historica por tienda.
- `CEDIS_SubstitutionRate`: tasa historica por CEDIS.

Para reducir leakage, si existe `CreatedAt`, las tasas se calculan como promedio historico previo a cada registro. Si no hay fecha util, se usa codificacion out-of-fold durante entrenamiento.

## Motor De Sustitutos

El recomendador no usa XGBoost ni IA generativa para elegir productos. XGBoost solo calcula `SubstitutionProbability` y `RiskLevel`.

Reglas del motor de sustitucion:

- El sustituto debe estar en la misma `Family` o `Familia`.
- Si existe `Subfamily` o `Subfamilia`, tambien debe coincidir.
- Se excluye el mismo `ProductId`.
- Se prioriza misma marca, misma presentacion o tamano, precio similar y mismo segmento/categoria.
- No recomienda productos de otra familia aunque el texto sea parecido.
- Si no hay candidato valido, devuelve `Sin sustituto válido disponible`.

Cada recomendacion valida incluye un `SimilarityScore` de `0` a `100` dentro del texto de salida, por ejemplo:

```text
12345 | Producto sustituto | score=92
```

## Conectar A Power BI

1. Ejecuta `python src/predict.py`.
2. Abre Power BI Desktop.
3. Selecciona `Obtener datos > Texto/CSV`.
4. Elige `outputs/substitution_predictions.csv`.
5. Carga la tabla.
6. Crea visuales con `RiskLevel`, `SubstitutionProbability`, `CEDIS`, `StoreId`, `Category` y `MainRiskReason`.
7. Configura actualizacion programada si el CSV se genera en una ruta compartida o si lo publicas a un origen compatible.

Tambien puedes cargar el CSV a SQL con una herramienta ETL o con `pandas.to_sql()` si agregas una conexion SQLAlchemy en un paso posterior.

## Metricas

- `Accuracy`: porcentaje global de clasificaciones correctas.
- `Precision`: de las lineas marcadas como sustitucion, cuantas realmente se sustituyeron.
- `Recall`: de las lineas realmente sustituidas, cuantas detecto el modelo.
- `F1`: balance entre precision y recall.
- `ROC-AUC`: capacidad del modelo para separar lineas con y sin sustitucion en distintos umbrales.
- `Confusion Matrix`: verdaderos negativos, falsos positivos, falsos negativos y verdaderos positivos.

En operacion, suele ser mas importante revisar `Recall` y `Precision` que solo `Accuracy`, porque las sustituciones tienden a ser minoritarias.
