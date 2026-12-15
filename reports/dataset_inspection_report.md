# Dataset Inspection Report: PromoGuardian / PPA Dataset

## Overview
This report documents the structural, statistical, and relational properties of the PPA (Promo Abuse / Multi-Account Fraud) dataset contained in `rasje-osfstorage-archive.zip`. The inspection was performed directly on the uncompressed raw dataset files prior to dashboard construction.

---

## 1. File Inventory & Specifications

| File Name | Size (Uncompressed) | Size (Compressed) | Format | Primary Role |
| :--- | :--- | :--- | :--- | :--- |
| `node.csv` | 135.78 MB | 8.59 MB | CSV | User node definitions, ground-truth labels, dummy feature vectors |
| `edge.csv` | 644.08 MB | 76.20 MB | CSV | User-user relationship graph with weights across 8 relation types |
| `readme.md` | 0.44 KB | 0.28 KB | Markdown | Author documentation on dataset structure and filtering |
| `Transactions/order_train.csv` | 1,549.91 MB | 507.65 MB | CSV | Historical training orders (May 13 - May 20) with anonymized entities |
| `Transactions/order_test.csv` | 1,487.14 MB | 502.37 MB | CSV | Test set transaction orders (May 20 - May 28) aligned with graph nodes |

---

## 2. File Contents & Field Definitions

### `node.csv`
- **Total Rows (Users):** 3,267,961
- **Columns:**
  - `id` (int64): Unique numerical user identifier (range: `0` to `3,267,960`).
  - `label` (int64): Class label (`-1` = Unknown/Unlabeled, `0` = Normal, `1` = Fraud).
  - `vec_0` to `vec_7` (float64): Dummy node feature matrix (constant `1.0` for all nodes).

### `edge.csv`
- **Total Rows (Edges):** 10,012,449
- **Columns:**
  - `src` (int64): Source user ID.
  - `dst` (int64): Destination user ID.
  - `r1_score` to `r8_score` (float64): Relational edge weights (0.0 to 1.0) indicating interaction strength across 8 relation types.

### `Transactions/order_train.csv` & `Transactions/order_test.csv`
- **Total Rows:**
  - `order_train.csv`: 22,456,547 transactions across 3,785,628 unique users.
  - `order_test.csv`: 21,478,704 transactions across 3,267,961 unique users (matches `node.csv` user set exactly).
- **Columns:**
  - `order_time` (string): Date of transaction (YYYY-MM-DD, e.g., `1000-05-13` to `1000-05-28`).
  - `sku_id` (int64): Anonymized product/item identifier.
  - `id` (int64): User ID performing the order.
  - `r1` to `r8` (float64/object): Anonymized shared entity identifiers (e.g., hashed IP, device ID, phone number, payment token, shipping address ID). Null when the order does not involve that specific relationship.

---

## 3. Ground Truth Label Distribution

| Label Code | Label Meaning | User Count | % of Total Users | % of Labeled Users |
| :--- | :--- | :--- | :--- | :--- |
| `-1` | **Unknown / Unlabeled** | 2,962,344 | 90.65% | N/A |
| `0` | **Normal User** | 237,084 | 7.25% | 77.58% |
| `1` | **Fraud User** | 68,533 | 2.10% | 22.42% |
| **Total** | | **3,267,961** | **100.00%** | **100.00%** |

> **Critical Warning:** Unknown users (`-1`) represent 90.65% of the graph. In all analytical modules and ML feature pipelines, **Unknown ≠ Normal**. Unknown users must not be assumed legitimate or treated as negative samples without explicit framing.

---

## 4. Relational Graph Structure (`edge.csv`)

| Relation | Edge Count (Non-Zero Weight) | % of Total Edges (10,012,449) | Dominant Relation Characteristics |
| :--- | :--- | :--- | :--- |
| `r6_score` | 7,404,702 | 73.95% | Primary linkage mechanism (e.g., shared Wi-Fi/IP/Device) |
| `r4_score` | 3,845,316 | 38.41% | High-density secondary linkage |
| `r7_score` | 855,891 | 8.55% | Medium-density structural linkage |
| `r8_score` | 582,558 | 5.82% | Medium-density behavioral linkage |
| `r1_score` | 552,601 | 5.52% | Specific entity sharing (e.g., payment/account) |
| `r5_score` | 94,055 | 0.94% | Specialized low-density relation |
| `r2_score` | 82,254 | 0.82% | Specialized low-density relation |
| `r3_score` | 4,246 | 0.04% | Rare, highly specific relation (e.g., identity hash) |

---

## 5. Temporal Coverage

- **Training Period (`order_train.csv`):** `1000-05-13` to `1000-05-20` (8 days)
- **Testing / Graph Period (`order_test.csv`):** `1000-05-20` to `1000-05-28` (9 days)
- **Time Granularity:** Daily granularity (`order_time` format `YYYY-MM-DD`). Sub-daily timestamps (hours/minutes/seconds) are not present.

---

## 6. Available vs. Unavailable Information

### Available Information
1. **Full Graph Topology:** 10.01M pair-wise weighted links across 8 relation types.
2. **Community & Group Structure:** Connected components, graph density, average degree, group size, small/fragmented group boundaries (<10 members).
3. **Transaction Logs:** 21.48M test transactions with product IDs (`sku_id`) and dates (`order_time`).
4. **Entity Sharing Keys:** Raw entity IDs for `r1`, `r3`, `r6`, `r7`, `r8` in transaction logs for multi-account co-occurrence analysis.
5. **Exact Ground-Truth Labels:** 68,533 verified fraud users and 237,084 verified normal users.

### Unavailable Information
1. **Intraday Timestamps:** Hour/minute/second data is absent.
2. **Unhashed Raw Metadata:** Real IP strings, device names, emails, phone numbers are anonymized into integer hashes or link weights.
3. **Node Feature Vectors:** `vec_0` to `vec_7` in `node.csv` are placeholder constants (`1.0`).
4. **Financial Values:** Order monetary values or transaction dollar amounts are omitted.

---

## 7. Feasibility of Proposed Dashboard Pages

All **10 proposed dashboard pages** are fully supported by the dataset:

1. **Page 1: Executive Overview** — Supported (Node totals, edge counts, fraud ratio, relation weights, daily volume).
2. **Page 2: User / Account Analytics** — Supported (Degree distribution, activity counts, top connected nodes).
3. **Page 3: Coordination Analysis** — Supported (Connected components, shared entities, group size distribution).
4. **Page 4: Relation / Network Analysis** — Supported (Interactive subgraph sampling with Plotly/NetworkX, node color coding by label).
5. **Page 5: Small / Fragmented Fraud Analysis** — Supported (Explicit analysis of fraud clusters <10 vs 10+ members).
6. **Page 6: Temporal Analysis** — Supported (Daily order activity, daily fraud activity, daily burstiness).
7. **Page 7: Fraud vs Normal Comparison** — Supported (Side-by-side comparative analytics on degree, activity, group size, relation diversity).
8. **Page 8: Data Quality & Label Analysis** — Supported (Missing value heatmaps, label coverage breakdown, Unknown ≠ Normal warnings).
9. **Page 9: Candidate Features for ML** — Supported (Feature matrix built strictly from verified graph and transaction metrics).
10. **Page 10: Candidate Fraud-Risk Investigation** — Supported (Exploratory rule-based risk calculator with customizable weights and user drill-down).

---

## 8. Potential Data Leakage & Preprocessing Notes

- **Graph Construction:** The graph in `edge.csv` was constructed by filtering the test set transactions (`order_test.csv`).
- **Data Splitting:** Training orders (`order_train.csv`) cover May 13–20, while test orders (`order_test.csv`) cover May 20–28.
- **Node Features:** Because `vec_0`..`vec_7` are constant 1.0, feature engineering must derive structural, graph-topological, and temporal metrics directly from `edge.csv` and `order_test.csv`.
