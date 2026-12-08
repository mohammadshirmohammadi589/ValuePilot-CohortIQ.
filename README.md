# CustomerGrowth Intelligence

**Customer Value, Retention & Marketing Intelligence** — a local-first Streamlit application with two independent analytics engines built from the supplied project notebooks.

- **ValuePilot** — customer value segmentation and historical high-future-revenue classification, following the supplied CLV notebook.
- **CohortIQ** — monthly cohort retention, cohort revenue, RFM segmentation and exploratory K-Means clustering, following the supplied Cohort Analysis notebook.

The two engines intentionally retain their different data scopes and cleaning rules. They are not merged into a single model.

## Quick start (Windows)

1. Extract the ZIP file.
2. Install Python 3.10–3.12 (64-bit recommended).
3. Open Command Prompt in the extracted `CustomerGrowth_Intelligence` folder.
4. Run:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser. Use the **Intelligence module** selector in the sidebar to switch between ValuePilot and CohortIQ.

macOS/Linux activation: `source .venv/bin/activate`.

## Data modes

- **Demo Mode** loads the supplied `online_retail_II.xlsx`, first worksheet (`Year 2009-2010`) only. The second worksheet is not automatically combined.
- **Client Data Mode** reads the first worksheet of an uploaded Excel file or the uploaded CSV. The selected upload is used for the selected module; no automatic fallback to demo data occurs. Use **Explore Demo Version** to explicitly switch back.
- ValuePilot requires the original eight fields, including Country. It applies the notebook's UK-only filter and fixed 2010 feature/outcome windows.
- CohortIQ requires Invoice, StockCode, Description, Quantity, InvoiceDate, Price and Customer ID. It includes all countries and analyzes the full observed period.
- A client file that does not support a module's required schema or methodology produces a visible error/limitation; it is not silently replaced by demo results.

## Original-methodology boundaries

### ValuePilot

The prediction is a binary classification of membership in the highest of three clusters formed from observed future-period revenue. It is **not monetary Customer Lifetime Value, profit, or a guarantee of future performance**. The notebook's feature window is March–May 2010 and its future outcome window is June–November 2010. The original evaluation concern (future target clusters are formed before the train/test split) is documented and retained rather than silently corrected.

### CohortIQ

Cohort retention is the percentage of customers from a first-purchase month who made a purchase in a later calendar month. Unobserved periods remain blank/NaN, not zero. RFM uses the notebook's percentile score rules and six explicit segments. K-Means uses log1p RFM, StandardScaler and silhouette-based K selection. This is retail purchase activity, **not SaaS subscription churn, GRR, NRR or subscription revenue retention**.

Full details: `docs/valuepilot_methodology.md`, `docs/cohortiq_methodology.md`, `docs/limitations.md` and `docs/deployment_guide.md`.

## Exports

Both modules provide downloadable CSV outputs for customer-level analysis, cohort matrices, segment summaries, model evaluation and cleaning audit reports. Review customer identifiers and privacy obligations before sharing exports.

## Tests and verification

Run:

```bash
python -m pytest -q
```

The package includes unit tests for both engines. The CohortIQ engine was also run against the included first worksheet: it produced 399,783 retained transaction rows, 4,298 customers, 19,036 invoices, 30 retained zero-price rows and two K-Means clusters selected by the original silhouette procedure. The unit suite result at packaging time is recorded in `docs/testing_summary.md`.

The Streamlit UI was not browser-tested in the build environment because Streamlit was not installed there. Install the requirements and launch locally to perform the final browser smoke test on your machine.

## Deployment and security

See `docs/deployment_guide.md`. This package is suitable for local evaluation and controlled internal pilots. It does **not** implement user authentication, role-based access, tenant isolation, billing, production audit logging or a complete privacy/security control plane. Do not publish a public instance that accepts confidential client data until those controls are designed and implemented.

## Project structure

```text
CustomerGrowth_Intelligence/
├── app.py
├── engines/
│   ├── valuepilot_engine.py
│   └── cohortiq_engine.py
├── utils/
├── data/demo/online_retail_II.xlsx
├── docs/
├── tests/
├── requirements.txt
└── Dockerfile
```
