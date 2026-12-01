# Summit Community Bank — Banking Performance & FDIC Peer Benchmark (Power BI)

A four-page Power BI dashboard for a **$1.7B community bank**: balance sheet, profitability, deposits, customers, loan credit risk, and a **live benchmark against ~770 real US banks** from the FDIC BankFind API.

> **Data note:** *Summit Community Bank* is a fictional bank. Its data (12K customers, 21K accounts, 2.5M transactions, 9.8K loans, Jan 2023 – Sep 2026) was generated with the Python script in [`generator/`](generator/gen_bank.py). The **peer data is real**: quarterly call-report data for every FDIC-insured bank with $1–5B in assets, pulled live from `api.fdic.gov` on refresh.

![Executive Overview](images/01-executive-overview.png)

## Pages

| Page | What it answers |
|---|---|
| **Executive Overview** | Assets, deposits, loans, YTD net income with year-over-year trend, quarterly earnings, deposit mix, loan book, scorecard vs peers and an auto-generated insight sentence |
| **Deposits & Customers** | Deposits by product over time, cost of deposits, digital adoption, new vs churned customers, customer segments, deposits by branch |
| **Loans & Credit Risk** | Originations, 30/60/90+ days past-due balances, NPL ratio vs peers, net charge-off rate, delinquency by credit tier, credit quality by product |
| **Peer Benchmark (FDIC)** | Summit vs the peer median, 25th/75th percentile and percentile rank on ROA, ROE, NIM, efficiency, noncurrent loans, loans-to-deposits and equity-to-assets; quarterly NPL and loan-to-deposit trends vs peers |

![Deposits & Customers](images/02-deposits-customers.png)
![Loans & Credit Risk](images/03-loans-credit-risk.png)
![Peer Benchmark](images/04-peer-benchmark-fdic.png)

## Key findings (YTD Sep 2026)

- **Profitability recovered after the 2023 rate shock**: ROA rose from 0.17% (2023) to **1.01%**, but still trails the peer median of **1.25%**.
- **Excess liquidity is the drag**: loans-to-deposits is **75%** vs a peer median of **86.5%**, which helps explain a **3.14% NIM** vs **3.76%** for peers.
- **Strong cost control**: efficiency ratio of **53.9%** beats **65%** of peers (median 59.5%).
- **Better credit quality**: NPL ratio **0.32%** vs **0.52%** peer median, with problems concentrated in subprime borrowers and personal/auto loans.

## Data model

Star/snowflake schema, 11 tables, ~100 DAX measures.

- **Facts:** `Transactions` (2.5M rows), `Account Balances` (monthly snapshot), `Loan Monthly` (monthly loan snapshot), `Financials` (monthly income statement & balance sheet), `FDIC Peers` (11K bank-quarters, live API)
- **Dimensions:** `Customers`, `Accounts`, `Loans`, `Branches`, `Date`, `Peer Metrics` (disconnected)
- Inactive relationships for origination, join and churn dates, activated with `USERELATIONSHIP`

## DAX techniques

- **Semi-additive snapshots**: balances read at the last month-end in context (`REMOVEFILTERS` + month-end variable), so quarter and year totals don't double count
- **Annualized ratios** (ROA, ROE, NIM, NCO) using the number of months in context, plus `DATESYTD` versions that match FDIC call-report definitions
- **Partial-year comparisons**: same-period-last-year logic that handles the incomplete 2026 year
- **Disconnected metric table + `SWITCH`**: one set of measures (Bank Value, Peer Median, P25/P75, Percentile Rank) works for all 7 metrics
- **Direction-aware percentile ranking** (lower is better for efficiency and noncurrent loans) using `PERCENTILEX.INC`, `MEDIANX` and table variables
- **Dynamic text and colour measures** for KPI trend labels (▲/▼, green/red) and the narrative insight

## Power Query

- Reads gzip-compressed CSVs directly (`Binary.Decompress`) through a `DataFolder` parameter, and combines four yearly transaction files
- Pages through the FDIC REST API (`Web.Contents` with relative query options, `List.Generate`), converts units ($ thousands → $) and percentages, and derives equity-to-assets

## Data quality checks

- Every account reconciles: opening balance + transactions = month-end balance (max difference $0.00)
- DAX results match independently computed figures from the generator (ROA, NIM, efficiency, NPL, loan-to-deposit, equity-to-assets)

## How to open

1. Clone the repo and open `Summit Community Bank.pbip` in Power BI Desktop.
2. In **Transform data → Manage parameters**, set `DataFolder` to your local `data\` folder (keep the trailing backslash).
3. Refresh. When asked, connect to `https://api.fdic.gov` with **Anonymous** access.

**Tools:** Power BI Desktop (PBIP/TMDL), DAX, Power Query (M), Python (data generation), FDIC BankFind API, AI (Claude)

**Built with AI:** AI handled the heavy lifting of the build; I designed the analysis, did the critical calculations and checked every number.

---
Built by **Bright Boateng**, Power BI Developer & Data Analyst | AI-Powered Analytics · [LinkedIn](https://www.linkedin.com/in/bright-boateng-999794383) · [GitHub](https://github.com/brightboatengjay-tech)
