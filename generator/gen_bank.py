"""Summit Community Bank - simulated retail bank dataset generator.
All data is synthetic. Period: Jan 2023 - Sep 2026 (monthly), aligned to FDIC call-report quarters.
Deposit balances reconcile exactly to transactions; loan balances follow amortization + prepayment
with a delinquency roll-rate model.
"""
import numpy as np, pandas as pd, os, sys
rng = np.random.default_rng(20261201)
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
os.makedirs(OUT, exist_ok=True)

MONTHS = pd.period_range("2023-01", "2026-09", freq="M")
M = len(MONTHS)
MEND = MONTHS.to_timestamp(how="end").normalize()
MSTART = MONTHS.to_timestamp(how="start")

# ---------- rate environment (annual %) ----------
ff = np.interp(np.arange(M), [0, 6, 20, 22, 23, 32, 34, 35, 44], [4.33, 5.33, 5.33, 4.83, 4.33, 4.33, 3.83, 3.58, 3.33])
dep_rate = {
    "Checking": lambda seg: np.where(seg in ("Small Business", "Commercial"), 0.15, 0.03) + 0 * ff,
    "Savings": lambda seg: 0.15 + 0.17 * ff,
    "Money Market": lambda seg: 0.4 + 0.55 * ff + (0.25 if seg in ("Commercial", "Private Banking") else 0),
    "CD": lambda seg: 0.6 + 0.75 * ff,
}

# ---------- branches ----------
br = [("Yonkers", "NY", "Westchester"), ("White Plains", "NY", "Westchester"), ("New Rochelle", "NY", "Westchester"),
      ("Peekskill", "NY", "Westchester"), ("Mount Kisco", "NY", "Westchester"), ("Poughkeepsie", "NY", "Hudson Valley"),
      ("Newburgh", "NY", "Hudson Valley"), ("Kingston", "NY", "Hudson Valley"), ("Beacon", "NY", "Hudson Valley"),
      ("Middletown", "NY", "Hudson Valley"), ("Stamford", "CT", "Fairfield County"), ("Norwalk", "CT", "Fairfield County"),
      ("Danbury", "CT", "Fairfield County"), ("Bridgeport", "CT", "Fairfield County"), ("Hackensack", "NJ", "North Jersey"),
      ("Paramus", "NJ", "North Jersey"), ("Morristown", "NJ", "North Jersey"), ("Paterson", "NJ", "North Jersey")]
NB = len(br)
branches = pd.DataFrame({"BranchID": np.arange(1, NB + 1), "Branch": [b[0] for b in br], "State": [b[1] for b in br],
                         "Region": [b[2] for b in br],
                         "OpenYear": rng.choice(np.arange(1968, 2016), NB)})
branch_w = rng.dirichlet(np.ones(NB) * 4)

# ---------- customers ----------
NC = 12000
seg = rng.choice(["Retail", "Small Business", "Commercial", "Private Banking"], NC, p=[0.82, 0.12, 0.025, 0.035])
existing = rng.random(NC) < 0.76
join = np.where(existing,
                rng.integers(pd.Timestamp("2008-01-01").value // 86400e9, pd.Timestamp("2022-12-31").value // 86400e9, NC),
                rng.integers(pd.Timestamp("2023-01-01").value // 86400e9, pd.Timestamp("2026-09-30").value // 86400e9, NC))
join = pd.to_datetime(join.astype("int64"), unit="D")
join_m = np.clip(((join.year - 2023) * 12 + join.month - 1).values, -1000, M - 1)   # month index (neg = before window)
score = np.clip(rng.normal(712, 62, NC), 520, 850).round().astype(int)
age = np.where(seg == "Retail", rng.choice(["18-24", "25-34", "35-44", "45-54", "55-64", "65+"], NC, p=[.09, .2, .2, .19, .17, .15]), "Business")
age = np.where(seg == "Private Banking", rng.choice(["35-44", "45-54", "55-64", "65+"], NC, p=[.15, .3, .3, .25]), age)
home = rng.choice(branches.BranchID, NC, p=branch_w)
# churn: monthly hazard by segment, starts at max(join, window start)
haz = pd.Series(seg).map({"Retail": 0.0062, "Small Business": 0.0045, "Commercial": 0.0025, "Private Banking": 0.003}).values
haz = haz * np.where(score < 640, 1.4, 1.0)
churn_m = np.full(NC, -1)
for i in range(NC):
    s = max(join_m[i] + 1, 0)
    if s >= M: continue
    u = rng.random(M - s) < haz[i]
    if u.any(): churn_m[i] = s + np.argmax(u)
churn_date = np.where(churn_m >= 0, (MSTART[np.clip(churn_m, 0, M - 1)] + pd.to_timedelta(rng.integers(0, 28, NC), "D")).values.astype("datetime64[ns]"), np.datetime64("NaT", "ns"))
customers = pd.DataFrame({"CustomerID": np.arange(100001, 100001 + NC), "Segment": seg, "AgeBand": age, "CreditScore": score,
                          "CreditTier": pd.cut(score, [0, 619, 679, 739, 799, 900], labels=["Subprime", "Near Prime", "Prime", "Prime Plus", "Super Prime"]).astype(str),
                          "HomeBranchID": home, "JoinDate": join.date, "ChurnDate": pd.to_datetime(churn_date).date})
customers["Status"] = np.where(churn_m >= 0, "Churned", "Active")

# ---------- accounts, balances, transactions ----------
mean_bal = {  # lognormal median by product x segment
    ("Checking", "Retail"): 4200, ("Checking", "Small Business"): 38000, ("Checking", "Commercial"): 420000, ("Checking", "Private Banking"): 95000,
    ("Savings", "Retail"): 9500, ("Savings", "Small Business"): 55000, ("Savings", "Commercial"): 300000, ("Savings", "Private Banking"): 160000,
    ("Money Market", "Retail"): 32000, ("Money Market", "Small Business"): 140000, ("Money Market", "Commercial"): 1300000, ("Money Market", "Private Banking"): 520000,
    ("CD", "Retail"): 42000, ("CD", "Small Business"): 120000, ("CD", "Commercial"): 900000, ("CD", "Private Banking"): 300000}
p_prod = {"Retail": (0.96, 0.55, 0.10, 0.11), "Small Business": (1.0, 0.35, 0.30, 0.12), "Commercial": (1.0, 0.25, 0.65, 0.20), "Private Banking": (1.0, 0.6, 0.7, 0.35)}
tx_rate = {"Checking": {"Retail": 2.6, "Small Business": 7.0, "Commercial": 11.0, "Private Banking": 4.0}}
# migration story: 2023 money leaves checking/savings toward MM/CD as rates rise
def drift(prod, m):
    y = m / 12
    if prod == "Checking": return (-0.004 if m < 12 else 0.0012) - 0.0018
    if prod == "Savings": return (-0.006 if m < 12 else 0.0008) - 0.00045
    if prod == "Money Market": return (0.007 if m < 20 else 0.0015) - 0.00045
    return 0.0

acc_rows, bal_rows, tx_parts = [], [], []
aid, tid = 500000, 0
PRODS = ["Checking", "Savings", "Money Market", "CD"]
TYPES_OUT = np.array(["Card Purchase", "ATM Withdrawal", "Bill Pay", "Transfer Out", "ACH Debit"])
TYPES_IN = np.array(["Direct Deposit", "Mobile Deposit", "Branch Deposit", "Transfer In", "ACH Credit"])
for i in range(NC):
    s_m = max(join_m[i], 0)
    end_m = churn_m[i] if churn_m[i] >= 0 else M  # account active months [open_m, end_m)
    sg = seg[i]
    for k, prod in enumerate(PRODS):
        if rng.random() > p_prod[sg][k]: continue
        # open month: existing customers' accounts mostly pre-window; some opened later
        if join_m[i] < 0 and rng.random() < (0.92 if prod == "Checking" else 0.82):
            open_m, open_date = -1, (join[i] + pd.Timedelta(days=int(rng.integers(0, 400)))).date()
            if pd.Timestamp(open_date) >= MSTART[0]: open_date = (MSTART[0] - pd.Timedelta(days=int(rng.integers(1, 200)))).date()
        else:
            lo = s_m if prod == "Checking" else min(s_m + int(rng.integers(0, 10)), M - 1)
            if prod in ("CD", "Money Market") and rng.random() < 0.5: lo = min(lo + int(rng.integers(0, 14)), M - 1)  # rate-chasing
            open_m = lo; open_date = (MSTART[open_m] + pd.Timedelta(days=int(rng.integers(0, 28)))).date()
        if open_m >= end_m: continue
        aid += 1
        close_m = end_m if end_m < M else -1
        if close_m < 0 and prod != "Checking" and rng.random() < 0.08:  # voluntary closure
            close_m = int(rng.integers(max(open_m, 0) + 2, M + 6))
            if close_m >= M: close_m = -1
        acc_rows.append((aid, customers.CustomerID[i], prod, open_date,
                         (MSTART[close_m] + pd.Timedelta(days=int(rng.integers(0, 28)))).date() if close_m >= 0 else None,
                         home[i] if rng.random() < .85 else int(rng.choice(branches.BranchID, p=branch_w))))
        first = max(open_m, 0); last = close_m if close_m >= 0 else M  # months with a balance snapshot: [first, last)
        n = last - first
        if n <= 0: continue
        med = 1.2 * mean_bal[(prod, sg)] * np.exp(0.25 * (score[i] - 712) / 62)
        b0 = med * np.exp(rng.normal(0, 0.9))
        if open_m >= 0: b0 *= rng.uniform(0.3, 1.0)
        mi = np.arange(first, last)
        steps = np.array([drift(prod, m) for m in mi]) + rng.normal(0, 0.06 if prod == "Checking" else 0.03, n)
        if prod == "CD": steps = np.zeros(n)
        target = b0 * np.exp(np.cumsum(steps))
        target = np.round(target, 2)
        rate = dep_rate[prod](sg)[mi] if prod != "Checking" else np.full(n, 0.15 if sg in ("Small Business", "Commercial") else 0.03)
        prev = np.concatenate([[b0 if open_m < 0 else 0.0], target[:-1]])
        interest = np.round(prev * rate / 100 / 12, 2)
        closing = close_m >= 0
        if closing:
            target = np.append(target, 0.0); prev = np.append(prev, target[-2]); interest = np.append(interest, 0.0)
            mi = np.append(mi, last); n += 1
        other = np.round(target - prev - interest, 2)
        # opening balance for pre-window accounts is carried in as Jan-2023 opening; snapshot from first month
        snap_n = n - 1 if closing else n
        for j in range(snap_n):
            pass
        bal_rows.append(pd.DataFrame({"AccountID": aid, "MonthIndex": mi[:snap_n], "Balance": target[:snap_n]}))
        # opening balance at window start for existing accounts
        if open_m < 0:
            bal_rows.append(pd.DataFrame({"AccountID": [aid], "MonthIndex": [-1], "Balance": [round(b0, 2)]}))
        # transactions
        lam = tx_rate.get(prod, {}).get(sg, 0.6 if prod == "Savings" else (0.4 if prod == "Money Market" else 0.0))
        cnt = np.maximum(rng.poisson(lam, n), (np.abs(other) > 0.005).astype(int))
        cnt = np.where(np.arange(n) == n - 1, np.maximum(cnt, 1), cnt) if closing else cnt
        tot = cnt.sum()
        if tot > 0:
            month_of = np.repeat(mi, cnt)
            scale = max(abs(np.median(target)) * 0.12, 25)
            amt = np.round(rng.lognormal(np.log(scale), 0.9, tot) * rng.choice([-1, 1], tot, p=[.55, .45]), 2)
            ends = np.cumsum(cnt) - 1
            starts = ends - cnt + 1
            sums = np.add.reduceat(amt, starts[cnt > 0]) if tot else 0
            amt[ends[cnt > 0]] += other[cnt > 0] - sums
            amt = np.round(amt, 2)
            typ = np.where(amt >= 0, rng.choice(TYPES_IN, tot, p=[.35, .2, .1, .25, .1]), rng.choice(TYPES_OUT, tot, p=[.45, .1, .2, .15, .1]))
            if prod != "Checking": typ = np.where(amt >= 0, "Transfer In", "Transfer Out")
            if closing: typ[-1] = "Account Closure"
            day = rng.integers(0, 28, tot)
            ch = np.where(np.isin(typ, ["ATM Withdrawal"]), "ATM", np.where(np.isin(typ, ["Branch Deposit", "Account Closure"]), "Branch",
                          np.where(np.isin(typ, ["Mobile Deposit"]), "Mobile", rng.choice(["Mobile", "Online", "Branch", "ATM"], tot, p=[.5, .3, .12, .08]))))
            ch = np.where(np.isin(typ, ["Direct Deposit", "ACH Credit", "ACH Debit"]), "ACH", np.where(typ == "Card Purchase", "Card", ch))
            tx_parts.append(pd.DataFrame({"AccountID": aid, "MonthIndex": month_of, "Day": day, "Type": typ, "Channel": ch, "Amount": amt}))
        ii = interest > 0
        if ii.any():
            tx_parts.append(pd.DataFrame({"AccountID": aid, "MonthIndex": mi[ii], "Day": 27, "Type": "Interest Credit", "Channel": "System", "Amount": interest[ii]}))

accounts = pd.DataFrame(acc_rows, columns=["AccountID", "CustomerID", "Product", "OpenDate", "CloseDate", "BranchID"])
bal = pd.concat(bal_rows, ignore_index=True)
tx = pd.concat(tx_parts, ignore_index=True)
tx = tx[tx.MonthIndex < M]
tx["Date"] = (MSTART[tx.MonthIndex.values] + pd.to_timedelta(tx.Day.values, "D")).date
tx = tx.sort_values(["Date", "AccountID"]).reset_index(drop=True)
tx.insert(0, "TransactionID", np.arange(1, len(tx) + 1))
tx = tx[["TransactionID", "AccountID", "Date", "Type", "Channel", "Amount"]]
bal["MonthEnd"] = np.where(bal.MonthIndex >= 0, MEND[np.clip(bal.MonthIndex, 0, M - 1)].date, pd.Timestamp("2022-12-31").date())
opening = bal[bal.MonthIndex == -1][["AccountID", "Balance"]].rename(columns={"Balance": "OpeningBalance"})
accounts = accounts.merge(opening, on="AccountID", how="left").fillna({"OpeningBalance": 0.0})
bal = bal[bal.MonthIndex >= 0][["AccountID", "MonthEnd", "Balance"]]
# deposit interest by month for financials
tx_m = tx.assign(MonthEnd=pd.to_datetime(tx.Date).dt.to_period("M"))

# ---------- loans ----------
LP = {  # product: (count_existing, new_per_month, median_amt, sigma, term_m, rate_spread_over_ff, annual_prepay, severity, risk_mult)
    "Residential Mortgage": (2625, 20.8, 330000, 0.45, 360, 2.2, 0.06, 0.25, 0.55),
    "Home Equity (HELOC)": (812, 11.7, 70000, 0.6, 120, 3.2, 0.12, 0.6, 0.8),
    "Auto": (1875, 44.2, 31000, 0.35, 66, 2.3, 0.15, 0.45, 1.3),
    "Personal": (1125, 33.8, 11000, 0.5, 42, 7.5, 0.12, 0.9, 2.2),
    "Small Business": (700, 9.1, 140000, 0.8, 84, 3.0, 0.08, 0.6, 1.5),
    "Commercial Real Estate": (150, 1.6, 2100000, 0.6, 120, 2.1, 0.05, 0.35, 0.7)}
def ff_at(m):  # fed funds by month index (pre-window history)
    if m >= 0: return ff[min(m, M - 1)]
    y = 2023 + m / 12
    return 0.15 if 2020.2 <= y < 2022.25 else (1.8 if y < 2020.2 else np.interp(y, [2022.25, 2023], [0.3, 4.3]))
loan_rows, lm_parts = [], []
lid = 900000
retail_ids = customers[customers.Segment.isin(["Retail", "Private Banking"])].CustomerID.values
biz_ids = customers[customers.Segment.isin(["Small Business", "Commercial"])].CustomerID.values
cscore = dict(zip(customers.CustomerID, customers.CreditScore)); chome = dict(zip(customers.CustomerID, customers.HomeBranchID))
cjoin = dict(zip(customers.CustomerID, join_m))
macro = 1 + 0.35 * np.sin(np.linspace(0, 3.2, M))  # mild credit stress cycle, peaking ~2025
for prod, (n_ex, n_new, med, sig, term, spread, prepay, sev, riskm) in LP.items():
    om_list = list(rng.integers(-96, 0, n_ex)) + [m for m in range(M) for _ in range(rng.poisson(n_new))]
    for om in om_list:
        pool = biz_ids if prod in ("Small Business", "Commercial Real Estate") else retail_ids
        cid = int(rng.choice(pool))
        if om >= 0 and cjoin[cid] > om: om = max(int(cjoin[cid]), om)
        if om >= M: continue
        sc = cscore[cid]
        if prod == "Personal" or prod == "Auto": sc = int(np.clip(sc + rng.normal(-25, 30), 520, 850))
        amt = round(med * np.exp(rng.normal(0, sig)) / 500) * 500
        rate = round(max(ff_at(om) + spread + (720 - sc) * 0.012 + rng.normal(0, 0.35), 2.5), 2)
        if prod == "Residential Mortgage": rate = round(max((ff_at(om) * 0.55 + 3.6) + (740 - sc) * 0.006 + rng.normal(0, .25), 2.6), 2)
        r = rate / 1200
        pay = amt * r / (1 - (1 + r) ** -term)
        smm = 1 - (1 - prepay) ** (1 / 12)
        lid += 1
        odate = (pd.Timestamp("2023-01-01") + pd.DateOffset(months=int(om)) + pd.Timedelta(days=int(rng.integers(0, 28)))).date()
        # roll forward to window start
        b = amt; age_m = 0; alive = True
        for _ in range(max(0, -om)):
            b = b * (1 + r) - pay; age_m += 1
            if b <= 1 or age_m >= term or rng.random() < smm: alive = False; break
        status, close_date = "Active", None
        if not alive:
            loan_rows.append((lid, cid, chome[cid], prod, odate, amt, rate, term, sc, "Paid Off", (pd.Timestamp("2023-01-01") + pd.DateOffset(months=int(om + age_m))).date()))
            continue
        dq = 0  # 0 current,1 30-59,2 60-89,3 90+
        pd_base = 0.0024 * riskm * np.exp((700 - sc) / 55)
        recs = []
        start = max(om, 0)
        for m in range(start, M):
            if m > om:
                b = max(b * (1 + r) - (pay if dq == 0 else 0), 0)  # delinquent loans don't amortize
                age_m += 1
            co = 0.0
            if m > om:
                if dq == 0:
                    if rng.random() < min(pd_base * macro[m] * (1.4 if age_m < 18 else 1.0), 0.25): dq = 1
                elif dq < 3:
                    dq = dq + 1 if rng.random() < (0.45 if dq == 1 else 0.6) else (0 if rng.random() < 0.6 else dq)
                else:
                    if rng.random() < 0.38:
                        co = round(b * sev, 2); status = "Charged Off"
            recs.append((m, round(b, 2), dq, co, round(b * r, 2) if dq < 3 else 0.0))
            if co > 0: close_date = MEND[m].date(); break
            if dq == 0 and (b <= 1 or age_m >= term or rng.random() < smm):
                if age_m < term and b > 1: recs[-1] = (m, 0.0, 0, 0.0, recs[-1][4])
                status = "Paid Off"; close_date = MEND[m].date(); break
        loan_rows.append((lid, cid, chome[cid], prod, odate, amt, rate, term, sc, status, close_date))
        rr = np.array(recs, dtype=float)
        lm_parts.append(pd.DataFrame({"LoanID": lid, "MonthIndex": rr[:, 0].astype(int), "Balance": rr[:, 1], "DPDBucket": rr[:, 2].astype(int),
                                      "ChargeOff": rr[:, 3], "InterestAccrued": rr[:, 4]}))
loans = pd.DataFrame(loan_rows, columns=["LoanID", "CustomerID", "BranchID", "Product", "OriginationDate", "OriginalAmount", "InterestRate", "TermMonths", "CreditScoreAtOrigination", "Status", "CloseDate"])
lm = pd.concat(lm_parts, ignore_index=True)
lm["MonthEnd"] = MEND[lm.MonthIndex.values].date
lm["DelinquencyStatus"] = lm.DPDBucket.map({0: "Current", 1: "30-59 DPD", 2: "60-89 DPD", 3: "90+ DPD"})
lm.loc[lm.ChargeOff > 0, "DelinquencyStatus"] = "Charged Off"
lm.loc[lm.ChargeOff > 0, "Balance"] = 0.0
# include closed paid-off loans before window? only loans alive in window kept in loan_monthly
loans = loans[loans.LoanID.isin(lm.LoanID)].reset_index(drop=True)

# ---------- financial statements (monthly) ----------
dep_tot = bal.assign(P=pd.to_datetime(bal.MonthEnd).dt.to_period("M")).groupby("P").Balance.sum().reindex(MONTHS).values
int_exp = tx[tx.Type == "Interest Credit"].assign(P=pd.to_datetime(tx[tx.Type == "Interest Credit"].Date).dt.to_period("M")).groupby("P").Amount.sum().reindex(MONTHS, fill_value=0).values
card = -tx[tx.Type == "Card Purchase"].assign(P=pd.to_datetime(tx[tx.Type == "Card Purchase"].Date).dt.to_period("M")).groupby("P").Amount.sum().reindex(MONTHS, fill_value=0).values
lmg = lm.groupby("MonthIndex")
loan_tot = lmg.Balance.sum().reindex(range(M)).values
loan_int = lmg.InterestAccrued.sum().reindex(range(M)).values
chg = lmg.ChargeOff.sum().reindex(range(M), fill_value=0).values
npl = lm[lm.DPDBucket == 3].groupby("MonthIndex").Balance.sum().reindex(range(M), fill_value=0).values
n_chk = accounts.assign(o=pd.to_datetime(accounts.OpenDate), c=pd.to_datetime(accounts.CloseDate))
active_accts = np.array([((n_chk.o <= MEND[m]) & ((n_chk.c.isna()) | (n_chk.c > MEND[m]))).sum() for m in range(M)])
rows = []
equity = None; allowance = None
for m in range(M):
    deposits = dep_tot[m]; loans_m = loan_tot[m]
    allow_req = 0.0105 * loans_m + 0.30 * npl[m]
    if allowance is None: allowance = allow_req
    provision = chg[m] + (allow_req - allowance); allowance = allow_req
    other_assets = 0.025 * deposits
    cash = 0.05 * deposits
    if equity is None: equity = 0.105 * (deposits / 0.86)
    other_liab = 0.012 * deposits
    securities = max(deposits + equity + other_liab - (loans_m - allowance) - cash - other_assets, 0.10 * deposits)
    borrowings = (loans_m - allowance) + cash + securities + other_assets - deposits - equity - other_liab
    sec_yield = 2.6 + 0.28 * (ff[m] - 3) + 0.4 * m / M
    int_inc_sec = securities * sec_yield / 1200 + cash * (ff[m] - 0.1) / 1200
    int_exp_borr = borrowings * (ff[m] + 0.35) / 1200
    nii = loan_int[m] + int_inc_sec - int_exp[m] - int_exp_borr
    fee = 0.0042 * card[m] + active_accts[m] * 4.5 + 60000
    opex = 0.62e6 + NB * 98000 + active_accts[m] * 24 + rng.normal(0, 60000)
    pretax = nii + fee - opex - provision
    tax = 0.235 * pretax
    ni = pretax - tax
    total_assets = (loans_m - allowance) + cash + securities + other_assets
    rows.append(dict(MonthEnd=MEND[m].date(), InterestIncomeLoans=loan_int[m], InterestIncomeSecurities=int_inc_sec, InterestExpenseDeposits=int_exp[m],
                     InterestExpenseBorrowings=int_exp_borr, NetInterestIncome=nii, NonInterestIncome=fee, NonInterestExpense=opex, ProvisionForCreditLosses=provision,
                     PreTaxIncome=pretax, IncomeTax=tax, NetIncome=ni, GrossLoans=loans_m, AllowanceForCreditLosses=allowance, Securities=securities, CashAndDueFromBanks=cash,
                     OtherAssets=other_assets, TotalAssets=total_assets, TotalDeposits=deposits, Borrowings=borrowings, OtherLiabilities=other_liab, Equity=equity,
                     EarningAssets=loans_m + securities + cash))
    equity = equity + ni * 0.62 + rng.normal(0, 250000)  # 38% dividend payout + AOCI noise
fin = pd.DataFrame(rows).round(2)

# ---------- write ----------
def w(df, name, gz=True):
    p = os.path.join(OUT, name + (".csv.gz" if gz else ".csv"))
    df.to_csv(p, index=False, compression="gzip" if gz else None)
    print(f"{name:18s} {len(df):>9,d} rows  {os.path.getsize(p)/1e6:6.1f} MB")
w(branches, "branches", False); w(customers, "customers"); w(accounts, "accounts"); w(bal, "account_balances")
for yr in (2023, 2024, 2025, 2026): w(tx[pd.to_datetime(tx.Date).dt.year == yr], f"transactions_{yr}")
w(loans, "loans"); w(lm[["LoanID", "MonthEnd", "Balance", "DelinquencyStatus", "ChargeOff", "InterestAccrued"]], "loan_monthly"); w(fin, "financials_monthly", False)

# ---------- reconciliation check ----------
chk = bal.merge(accounts[["AccountID", "OpeningBalance"]], on="AccountID")
last = bal.sort_values("MonthEnd").groupby("AccountID").Balance.last()
flows = tx.groupby("AccountID").Amount.sum()
closed = accounts.set_index("AccountID").CloseDate.notna()
endbal = last.where(~closed.reindex(last.index, fill_value=False), 0.0)
diff = (accounts.set_index("AccountID").OpeningBalance + flows.reindex(accounts.AccountID, fill_value=0).values - endbal.reindex(accounts.AccountID, fill_value=0).values).abs()
print("max reconciliation diff:", round(diff.max(), 2))
q = fin.iloc[[2, 14, 26, 38, 44]][["MonthEnd", "TotalAssets", "TotalDeposits", "GrossLoans", "Equity", "NetIncome", "NetInterestIncome", "NonInterestExpense", "NonInterestIncome"]]
print(q.to_string())
ytd = fin[pd.to_datetime(fin.MonthEnd).dt.year == 2026]
print("2026 YTD ROA %:", round(ytd.NetIncome.sum() / ytd.TotalAssets.mean() * 12 / len(ytd) * 100, 2),
      "ROE %:", round(ytd.NetIncome.sum() / ytd.Equity.mean() * 12 / len(ytd) * 100, 2),
      "NIM %:", round(ytd.NetInterestIncome.sum() / ytd.EarningAssets.mean() * 12 / len(ytd) * 100, 2),
      "Eff %:", round(ytd.NonInterestExpense.sum() / (ytd.NetInterestIncome.sum() + ytd.NonInterestIncome.sum()) * 100, 1),
      "NPL %:", round(npl[-1] / loan_tot[-1] * 100, 2), "L/D %:", round(loan_tot[-1] / dep_tot[-1] * 100, 1),
      "Eq/A %:", round(fin.Equity.iloc[-1] / fin.TotalAssets.iloc[-1] * 100, 2))
print("annual charge-off rate % by year:", (lm.assign(y=pd.to_datetime(lm.MonthEnd).dt.year).groupby("y").ChargeOff.sum() / (lm.assign(y=pd.to_datetime(lm.MonthEnd).dt.year).groupby("y").Balance.sum() / 12) * 100).round(2).to_dict())
print("card purchases/mo", round(card.mean()), "fee/mo", round(fin.NonInterestIncome.mean()))
print(customers.Status.value_counts().to_dict(), accounts.Product.value_counts().to_dict())
print(loans.groupby("Product").size().to_dict())
