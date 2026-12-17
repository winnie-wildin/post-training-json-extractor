"""Synthetic Indian bank-statement records (source_category="statement").

Layouts:
  narration_table   - ICICI-style: Date | Narration | Chq./Ref.No. | Value Dt | Withdrawal | Deposit | Closing Balance,
                      Indian digit grouping, STATEMENT SUMMARY block (practice layout)
  debit_credit_cols - Txn Date | Value Date | Description | Ref | Debit | Credit | Balance, international grouping,
                      Total Debits/Credits footer (practice layout)
  amount_drcr       - NEW: single Amount column with DR/CR marker, balance with CR suffix, summary at the end
  passbook_pipes    - NEW: pipe-delimited table with S.No, B/F opening row, account summary at the top

All answer values are computed from the generated transaction list, never parsed from text.
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import random
import re

from gen.common import (CITIES, FIRST, LAST, COMPANY_A, STREETS, Field, build_record, inr, intl, num, person)

QUESTIONS = [
    "Summarise this statement's account information and transactions in the given JSON structure.",
    "Pull the statement period, balances and transactions from this document.",
    "Read this bank statement and fill in the requested fields.",
    "Extract the account statement details according to the schema.",
    "Fill in the schema using this account statement.",
    "What does this bank statement show? Answer using the schema.",
    "Extract the requested account and transaction figures from this statement.",
]

# (upper name, title name, IFSC prefix)
BANKS = [("HDFC BANK", "HDFC Bank", "HDFC"), ("ICICI BANK", "ICICI Bank", "ICIC"),
         ("STATE BANK OF INDIA", "State Bank of India", "SBIN"), ("AXIS BANK", "Axis Bank", "UTIB"),
         ("KOTAK MAHINDRA BANK", "Kotak Mahindra Bank", "KKBK"), ("CANARA BANK", "Canara Bank", "CNRB"),
         ("PUNJAB NATIONAL BANK", "Punjab National Bank", "PUNB"), ("BANK OF BARODA", "Bank of Baroda", "BARB"),
         ("YES BANK", "Yes Bank", "YESB"), ("IDFC FIRST BANK", "IDFC First Bank", "IDFB"),
         ("UNION BANK OF INDIA", "Union Bank of India", "UBIN"), ("INDUSIND BANK", "IndusInd Bank", "INDB")]
BRANCH_SUFFIX = ["MG Road", "Main", "City Centre", "Industrial Area", "Station Road", "Civil Lines", "Market Yard"]
MERCHANTS = [("SHIV MEDICAL STORE", "shivmedical"), ("APOLLO HOSPITALS", "apollohospitals"), ("NOBROKER", "nobroker"),
             ("UPSTOX", "upstox"), ("ACKO GENERAL", "acko"), ("NETFLIX", "netflix"), ("SWIGGY", "swiggy"),
             ("ZOMATO", "zomato"), ("BIGBASKET", "bigbasket"), ("CROMA", "croma"), ("V MART", "vmart"),
             ("DAV PUBLIC SCHOOL", "davschool"), ("CESC KOLKATA", "cesc"), ("BHARAT GAS", "bharatgas"),
             ("TAJ HOTELS IHCL", "tajhotels"), ("MYNTRA", "myntra"), ("KALYAN JEWELLERS", "kalyanjewellers"),
             ("BARBEQUE NATION", "barbequenation"), ("MORE SUPERMARKET", "moreretail"), ("GOIBIBO", "goibibo"),
             ("SBI LIFE", "sbilife"), ("ADANI ELECTRICITY", "adanielectricity"), ("TNEB TANGEDCO", "tangedco"),
             ("CULT FIT", "cultfit"), ("KFC INDIA", "kfcindia"), ("BAJAJ ELECTRONICS", "bajajelectronics"),
             ("CAFE COFFEE DAY", "ccd"), ("WESTSIDE", "westside"), ("BATA INDIA", "bata"), ("TATA PLAY", "tataplay"),
             ("MYGATE SOCIETY", "mygate"), ("METROPOLIS LABS", "metropolis"), ("BALAJI GENERAL STORE", "balajigeneral"),
             ("LAXMI MILK DAIRY", "laxmidairy"), ("SPAR HYPERMARKET", "spar"), ("PARADISE BIRYANI", "paradisebiryani"),
             ("GUPTA EYE CARE", "guptaeyecare"), ("AAKASH INSTITUTE", "aakash"), ("DIGIT INSURANCE", "godigit"),
             ("ROYAL TAILORS", "royaltailors"), ("SHREE GANESH KIRANA", "ganeshkirana"), ("BIKANERVALA", "bikanervala")]
PSPS = ["ybl", "okicici", "oksbi", "okhdfcbank", "paytm", "axl"]
ATM_LOC = ["MG ROAD", "T NAGAR", "SECTOR 18", "ANDHERI W", "KORAMANGALA", "CONNAUGHT PL", "BANJARA HILLS", "SALT LAKE"]
ACH = ["BAJAJ FINANCE EMI", "HDFC MF SIP", "LIC OF INDIA", "ICICI PRU", "SBI MF SIP", "TATA CAPITAL EMI"]
IFSC_SRC = ["HDFC0", "UTIB0", "ICIC0", "SBIN0", "KKBK0"]
EMPLOYER_SFX = ["ENERGY LTD", "ENTERPRISES LTD", "POWER LTD", "DAIRY LTD", "INDUSTRIES", "SOFTWARE LTD", "PHARMA LTD"]
NEFT_SFX = ["FINCORP PVT LTD", "FINVEST PVT LTD", "GARMENTS PVT LTD", "SOLUTIONS PVT LTD", "INFRASTRUCTURE PVT LTD",
            "INDUSTRIES PVT LTD", "LEASING PVT LTD", "CERAMICS PVT LTD", "TEXTILES PVT LTD", "METALS PVT LTD",
            "GRANITES PVT LTD", "CEMENTS PVT LTD", "SOFTECH PVT LTD", "SOLVEX PVT LTD"]
TOWNS = ["RAJKOT", "SURAT", "HOSUR", "MEWAR", "TIRUPUR", "UJJAIN", "MITTAL", "DESAI", "VINAYAK", "GOYAL", "INDUS",
         "BHANDARI", "SIDDHIVINAYAK", "SHYAM", "AYYAPPA", "DALMIA", "HINDUSTAN", "KEJRIWAL", "VIDARBHA", "KASHI", "IYER"]


class Txn:
    __slots__ = ("date", "vdate", "narr", "ref", "debit", "credit", "bal", "kind")

    def __init__(self, date, vdate, narr, ref, debit, credit, kind):
        self.date, self.vdate, self.narr, self.ref = date, vdate, narr, ref
        self.debit, self.credit, self.kind, self.bal = debit, credit, kind, None


def _amt(rng, lo, hi):
    return round(rng.uniform(lo, hi), 2)


def _digits(rng, n):
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _first(rng):
    return rng.choice(FIRST + ["ISAAC", "GEETIKA", "ADYA", "WYATT", "LOPA", "TEERTH", "OVIYA", "CHARITA", "MEKHALA",
                               "YASHODA", "NAKSH", "WISHI", "EKANSH", "LILA", "HITESH", "AVNI", "RIA", "JALSA"]).upper()


def _make_txn(rng, d, balance):
    """Pick a transaction type; returns Txn (balance is filled later)."""
    r = rng.random()
    vd = d
    if r < 0.30:  # UPI merchant debit
        m, h = rng.choice(MERCHANTS)
        ref = _digits(rng, 12)
        return Txn(d, vd, f"UPI/{ref}/{m}/{h}@{rng.choice(PSPS)}", ref, _amt(rng, 90, 5000), 0.0, "upi")
    if r < 0.40:  # UPI P2P, either direction
        nm = _first(rng)
        ref = _digits(rng, 12)
        h = f"{nm.lower()}{rng.randint(1, 99)}@{rng.choice(PSPS)}"
        a = _amt(rng, 500, 15000)
        if rng.random() < 0.55:
            return Txn(d, vd, f"UPI/{ref}/{nm}/{h}", ref, 0.0, a, "upi_cr")
        return Txn(d, vd, f"UPI/{ref}/{nm}/{h}", ref, a, 0.0, "upi")
    if r < 0.50:
        return Txn(d, vd, f"ATM WDL/{rng.randint(1000, 9999)}/{rng.choice(ATM_LOC)}", _digits(rng, 6),
                   _amt(rng, 500, 20000) if rng.random() < 0.85 else float(rng.randint(1, 20) * 500), 0.0, "atm")
    if r < 0.58:
        ref = _digits(rng, 12)
        if rng.random() < 0.15:
            vd = d + dt.timedelta(days=1)
        return Txn(d, vd, f"IMPS/P2A/{ref}/{_first(rng)}", ref, _amt(rng, 1000, 50000), 0.0, "imps")
    if r < 0.65:
        no = _digits(rng, 6)
        if rng.random() < 0.55:
            vd = d + dt.timedelta(days=rng.choice([1, 1, 2]))
        return Txn(d, vd, f"CHQ PAID-{no}-{rng.choice(LAST).upper().replace(chr(39), '')}", no,
                   _amt(rng, 5000, 140000), 0.0, "chq")
    if r < 0.73:
        return Txn(d, vd, f"ACH D-{rng.choice(ACH)}-{_digits(rng, 7)}", "", _amt(rng, 2000, 25000), 0.0, "ach")
    if r < 0.80:
        return Txn(d, vd, "SMS ALERT CHARGES", "", _amt(rng, 15, 60), 0.0, "sms")
    if r < 0.90:
        ref = "N" + _digits(rng, 10)
        src = rng.choice(IFSC_SRC) + _digits(rng, 4)
        if rng.random() < 0.15:
            vd = d + dt.timedelta(days=1)
        return Txn(d, vd, f"NEFT CR-{src}-{rng.choice(TOWNS)} {rng.choice(NEFT_SFX)}", ref, 0.0,
                   _amt(rng, 10000, 300000), "neft")
    if r < 0.95:
        return Txn(d, vd, f"SALARY CREDIT {rng.choice(TOWNS)} {rng.choice(EMPLOYER_SFX)}", "", 0.0,
                   _amt(rng, 60000, 260000), "salary")
    q = rng.choice(["01-01", "01-04", "01-07", "01-10"])
    y = d.year
    qend = {"01-01": "31-03", "01-04": "30-06", "01-07": "30-09", "01-10": "31-12"}[q]
    return Txn(d, vd, f"INT.PD:{q}-{y} TO {qend}-{y}", "", 0.0, _amt(rng, 100, 2500), "int")


def _month_add(d, k):
    m = d.month - 1 + k
    return dt.date(d.year + m // 12, m % 12 + 1, 1)


def _gen_txns(rng):
    months = rng.choices([1, 2, 3], weights=[4, 3, 3])[0]
    start = dt.date(rng.choice([2025, 2026]), rng.randint(1, 12), 1)
    end_m = _month_add(start, months - 1)
    end = dt.date(end_m.year, end_m.month, calendar.monthrange(end_m.year, end_m.month)[1])
    n = rng.choices([rng.randint(10, 25), rng.randint(26, 60), rng.randint(60, 110)], weights=[4, 3, 4])[0]
    days = sorted(start + dt.timedelta(days=rng.randint(0, (end - start).days)) for _ in range(n))
    opening = _amt(rng, 20000, 400000)
    bal = opening
    txns = []
    for d in days:
        for _ in range(5):
            t = _make_txn(rng, d, bal)
            if t.debit and bal - t.debit < 500:
                continue
            break
        else:
            t = Txn(d, d, f"NEFT CR-{rng.choice(IFSC_SRC)}{_digits(rng, 4)}-{rng.choice(TOWNS)} {rng.choice(NEFT_SFX)}",
                    "N" + _digits(rng, 10), 0.0, _amt(rng, 50000, 200000), "neft")
        bal = round(bal - t.debit + t.credit, 2)
        t.bal = bal
        txns.append(t)
    return start, end, opening, txns


def _unique_extremes(txns):
    debits = [t.debit for t in txns if t.debit]
    credits = [t.credit for t in txns if t.credit]
    bals = [t.bal for t in txns]
    if not debits or not credits:
        return False
    return (debits.count(max(debits)) == 1 and credits.count(max(credits)) == 1 and bals.count(min(bals)) == 1)


# ---------------- formatting / OCR noise ----------------
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _noisy_num(s: str, rng, p: float) -> str:
    """Formatting-only OCR corruption: recoverable by a careful reader."""
    if rng.random() > p:
        return s
    k = rng.random()
    if k < 0.35 and "." in s:
        i = s.rfind(".")
        return s[:i] + rng.choice(["·", "-"]) + s[i + 1:]
    if k < 0.65 and "," in s:
        return s.replace(",", ".")
    if k < 0.85:
        i = rng.randrange(len(s))
        if s[i].isdigit():
            return s[:i] + s[i].translate(SUP) + s[i + 1:]
    return s


def _noisy_text(s: str, rng, p: float) -> str:
    if rng.random() > p:
        return s
    subs = [("Jan", "Jar"), ("0", "o"), ("Feb", "Fe"), ("l", "1"), ("O", "0")]
    a, b = rng.choice(subs)
    if a in s:
        i = s.find(a)
        return s[:i] + b + s[i + len(a):]
    return s


def _join(tokens, rng, p_nl):
    out = tokens[0]
    for t in tokens[1:]:
        out += ("\n" if rng.random() < p_nl else " ") + t
    return out


def _acct_type_text(rng, kind, layout):
    if layout == "narration_table":
        return {"Savings": rng.choice(["SAVINGS ACCOUNT", "SAVINGS ACCOUNT - REGULAR"]), "Current": "CURRENT ACCOUNT"}[kind]
    if layout == "passbook_pipes":
        return {"Savings": "Savings Bank Account", "Current": "Current Account"}[kind]
    if layout == "amount_drcr":
        return {"Savings": "SAVINGS", "Current": "CURRENT"}[kind]
    return kind


# ---------------- layouts ----------------
def _render_narration_table(rng, a, txns, dfmt, noise):
    f = inr
    D = lambda d: d.strftime(dfmt)
    hdr_bank = a["bank_print"]
    head = [
        hdr_bank,
        rng.choice(["Page No .: 1", "Page No No.: 1", "Page No.: 1"]),
        f"Account Branch : {a['branch']}",
        a["holder"],
    ]
    if a["cust_id"]:
        head.append(f"Cust ID : {a['cust_id']}")
    if a["joint"]:
        head.append(f"JOINT HOLDERS : {a['joint']}")
    head.append(f"Account No : {a['acct_no']}")
    head.append(a["addr1"])
    head.append(f"A/C Open Date : {D(a['open_date'])}")
    head.append(a["addr2"])
    head.append("Account Status : Regular")
    head.append(f"RTGS/NEFT IFSC : {a['ifsc']}" + (f" MICR : {a['micr']}" if a["micr"] else ""))
    head.append(f"Product : {a['type_text']}")
    if a["nomination"]:
        head.append(f"Nomination : {a['nomination']}")
    head.append(f"Statement of account From : {D(a['start'])} To : {D(a['end'])}")
    # OCR reading-order shuffle of a few header lines
    if rng.random() < 0.4:
        i = rng.randint(0, 5)
        head[i], head[i + 1] = head[i + 1], head[i]
    col = rng.choice(["Date Narration\nChq./Ref.No. Value Dt Withdrawal Amt. Deposit Amt. Closing Balance",
                      "Date Narration\nChq./Ref.No. Value Dt Withdrawal Amt. Deposit Amt.\nClosing Balance",
                      "Date Narration\nChq./Ref.No. Value Dt Withdrawal Amt. Deposit Amt. Balance"])
    lines = head + [col]
    per_page = rng.randint(18, 26)
    page = 1
    for i, t in enumerate(txns):
        if i and i % per_page == 0:
            page += 1
            lines.append("")
            lines.append(rng.choice([f"{hdr_bank}\nPage No .: {page}", f"Page No .: {page}\n{hdr_bank}"]))
            lines.append(col)
        amt = _noisy_num(f(t.debit or t.credit), rng, noise)
        bal = _noisy_num(f(t.bal), rng, noise)
        toks = [_noisy_text(f"{D(t.date)} {t.narr}", rng, noise / 2)]
        if t.ref:
            toks.append(t.ref)
        toks += [D(t.vdate), amt, bal]
        lines.append(_join(toks, rng, 0.55))
    lines.append(rng.choice(["STATEMENT SUMMARY :-", "STATEMENT SUMMARY :"]))
    dr = sum(1 for t in txns if t.debit)
    cr = len(txns) - dr
    summ_vals = [f(a["opening"]), str(dr), str(cr), f(a["tot_dr"]), f(a["tot_cr"]), f(a["closing"])]
    lines.append(rng.choice(["Opening Balance Dr Count Cr Count\nDebits\nCredits Closing Bal",
                             "Credits Closing Bal\nOpening Balance Dr Count\nCr Count\nDebits",
                             "Opening Balance\nDr Count Cr Count\nDebits\nCredits Closing Bal"]))
    lines.append(_join(summ_vals, rng, 0.4))
    lines.append(f"Generated On: {D(a['end'])} Generated By: system. This is a computer generated statement and "
                 f"does not require signature.")
    return "\n".join(lines)


def _render_debit_credit_cols(rng, a, txns, dfmt, noise):
    f = intl
    D = lambda d: d.strftime(dfmt)
    bank = a["bank_print"]
    ifsc_txt = a["ifsc"] if rng.random() > 0.1 else a["ifsc"][:6] + " " + a["ifsc"][6:]
    top = f"Branch: {a['branch']} IFS Code: {ifsc_txt}" + (f" MICR Code: {a['micr']}" if a["micr"] else "")
    head = [bank, top, "Account Name", f": {a['holder']}"]
    if a["joint"]:
        head += ["Joint Holder", f": {a['joint']}"]
    head += ["Account Number", f": {a['acct_no']}", "Address", f": {a['addr1']}, {a['addr2_city']} - {a['pin']}"]
    head += [rng.choice([f"Account Type : {a['type_text']}", f"Account Type\n: {a['type_text']}"])]
    if a["cust_id"]:
        head += ["CIF No.", f": {a['cust_id']}"]
    head += [f"Balance as on {D(a['start'])}", f": {f(a['opening'])}"]
    if a["nomination"]:
        head += [rng.choice([f"Nomination : {a['nomination']}", f"Nomination\n{a['nomination']}"])]
    head += [f"Account Statement from {D(a['start'])} to {D(a['end'])}"]
    col_opts = ["Txn Date Value Date\nDescription\nRef No./Cheque No. Debit Credit Balance",
                "Txn Date\nValue\nDate\nDescription\nRef No./Cheque\nNo.\nDebit Credit Balance",
                "Value\nNo.\nDebit Credit Balance\nDate\nDescription\nRef No./Cheque\nTxn Date"]
    col = rng.choice(col_opts[:2])
    split_dates = rng.random() < 0.4
    lines = head + [col]
    per_page = rng.randint(18, 24)
    n_pages = (len(txns) - 1) // per_page + 1
    page = 1
    for i, t in enumerate(txns):
        if i and i % per_page == 0:
            lines.append(f"Page {page} of {n_pages}")
            page += 1
            lines += ["", bank, top, rng.choice(col_opts)]
        amt = _noisy_num(f(t.debit or t.credit), rng, noise)
        bal = _noisy_num(f(t.bal), rng, noise)
        pipe = "|" if rng.random() < 0.08 else ""
        if split_dates and rng.random() < 0.8:
            d1 = t.date.strftime(dfmt)
            parts = d1.rsplit(" ", 1) if " " in d1 else [d1, ""]
            v1 = t.vdate.strftime(dfmt).rsplit(" ", 1) if " " in d1 else [t.vdate.strftime(dfmt), ""]
            dl = f"{parts[0]} {v1[0]}" + (f"\n{parts[1]} {v1[1]}" if parts[1] else "")
            toks = [_noisy_text(dl, rng, noise / 2), pipe + t.narr]
        else:
            toks = [_noisy_text(f"{D(t.date)} {D(t.vdate)} {pipe}{t.narr}", rng, noise / 2)]
        if t.ref:
            toks.append(t.ref)
        toks += [amt, bal]
        row = _join(toks, rng, 0.5)
        if rng.random() < 0.04:  # OCR puts amounts before the description
            rl = row.split("\n")
            if len(rl) > 2:
                row = "\n".join(rl[-2:] + rl[:-2])
        lines.append(row)
    lines += ["Total Debits", f(a["tot_dr"]), "Total Credits", f(a["tot_cr"]),
              f"Closing Balance as on {D(a['end'])}", f(a["closing"]),
              "** This is a computer generated statement. Please do not share your OTP, PIN or password with anyone.",
              f"Page {n_pages} of {n_pages}"]
    return "\n".join(lines)


def _render_amount_drcr(rng, a, txns, dfmt, noise):
    f = rng.choice([inr, intl])
    D = lambda d: d.strftime(dfmt)
    lines = [a["bank_print"], rng.choice(["STATEMENT OF ACCOUNT", "Account Statement", "Statement of Account"]),
             f"Branch : {a['branch']}", f"IFSC : {a['ifsc']}" + (f"   MICR : {a['micr']}" if a["micr"] else ""),
             f"Customer Name : {a['holder']}"]
    if a["joint"]:
        lines.append(f"Joint Holder(s) : {a['joint']}")
    if a["cust_id"]:
        lines.append(f"Customer ID : {a['cust_id']}")
    lines += [f"A/c No. : {a['acct_no']}   A/c Type : {a['type_text']}",
              f"Address : {a['addr1']}, {a['addr2_city']} {a['pin']}"]
    if a["nomination"]:
        lines.append(f"Nominee : {a['nomination']}")
    lines += [f"Statement Period : {D(a['start'])} to {D(a['end'])}", f"Opening Balance : {f(a['opening'])} CR", "",
              rng.choice(["Tran Date Particulars Chq/Ref No Amount Dr/Cr Balance",
                          "Date | Particulars | Instrument No | Amount | Type | Balance"])]
    for t in txns:
        amt = _noisy_num(f(t.debit or t.credit), rng, noise)
        dc = ("DR" if t.debit else "CR") if rng.random() < 0.7 else ("Dr" if t.debit else "Cr")
        toks = [_noisy_text(f"{D(t.date)} {t.narr}", rng, noise / 2)]
        if t.ref:
            toks.append(t.ref)
        toks += [f"{amt} {dc}", f"{_noisy_num(f(t.bal), rng, noise)} CR"]
        lines.append(_join(toks, rng, 0.35))
    dr = sum(1 for t in txns if t.debit)
    cr = len(txns) - dr
    lines += ["", "SUMMARY", f"Opening Balance : {f(a['opening'])}",
              f"Total Withdrawals ({dr}) : {f(a['tot_dr'])}", f"Total Deposits ({cr}) : {f(a['tot_cr'])}",
              f"Closing Balance : {f(a['closing'])} CR",
              "This is a system generated statement and needs no signature."]
    return "\n".join(lines)


def _render_passbook_pipes(rng, a, txns, dfmt, noise):
    f = rng.choice([inr, intl])
    D = lambda d: d.strftime(dfmt)
    dr = sum(1 for t in txns if t.debit)
    cr = len(txns) - dr
    lines = [f"{a['bank_print']} - {a['branch']}",
             f"IFSC: {a['ifsc']}" + (f" | MICR: {a['micr']}" if a["micr"] else ""),
             f"A/C HOLDER: {a['holder'].upper() if rng.random() < 0.3 else a['holder']}"]
    if a["joint"]:
        lines.append(f"SECOND HOLDER: {a['joint']}")
    lines.append(f"A/C NO: {a['acct_no']}" + (f" | CUST ID: {a['cust_id']}" if a["cust_id"] else ""))
    lines.append(f"A/C TYPE: {a['type_text']}" + (f" | NOMINATION: {a['nomination']}" if a["nomination"] else ""))
    lines += ["ACCOUNT SUMMARY", "| Opening Balance | Total Debits | Total Credits | Closing Balance |",
              f"| {f(a['opening'])} | {f(a['tot_dr'])} | {f(a['tot_cr'])} | {f(a['closing'])} |",
              f"No. of Debits: {dr}   No. of Credits: {cr}",
              f"TRANSACTIONS FROM {D(a['start'])} TO {D(a['end'])}",
              "| S.No | Date | Description | Cheque/Ref | Withdrawals | Deposits | Balance |",
              f"| | {D(a['start'])} | BALANCE B/F | | | | {f(a['opening'])} |"]
    for i, t in enumerate(txns, 1):
        w = _noisy_num(f(t.debit), rng, noise) if t.debit else ""
        dpt = _noisy_num(f(t.credit), rng, noise) if t.credit else ""
        row = f"| {i} | {D(t.date)} | {t.narr} | {t.ref} | {w} | {dpt} | {_noisy_num(f(t.bal), rng, noise)} |"
        if rng.random() < 0.06:
            row = row.replace(" | ", "\n| ", 1)
        lines.append(row)
        if i % 30 == 0 and i < len(txns):
            lines += [f"| | | CARRIED FORWARD | | | | {f(t.bal)} |", "", f"--- Page {i // 30 + 1} ---",
                      "| S.No | Date | Description | Cheque/Ref | Withdrawals | Deposits | Balance |",
                      f"| | | BROUGHT FORWARD | | | | {f(t.bal)} |"]
    lines.append("*** End of Statement ***")
    return "\n".join(lines)


LAYOUTS = {"narration_table": (_render_narration_table, ["%d %b %Y", "%d/%m/%Y"]),
           "debit_credit_cols": (_render_debit_credit_cols, ["%d %b %Y", "%d-%m-%Y"]),
           "amount_drcr": (_render_amount_drcr, ["%d-%m-%Y", "%d-%b-%Y", "%d/%m/%Y"]),
           "passbook_pipes": (_render_passbook_pipes, ["%d %b %Y", "%d.%m.%Y", "%d-%b-%Y"])}

GROUP_DESC_REAL = {
    "analysis": "Figures worked out from the transaction rows.",
    "computed_figures": "Figures worked out from the transaction rows.",
    "summary": "Balances and totals for the period.", "balances": "Balances and totals for the period.",
    "account_summary": "Balances and totals for the period.",
    "account": "The account this statement is for.", "account_details": "The account this statement is for.",
    "account_info": "The account this statement is for.",
    "period": "The period covered by the statement.", "statement_period": "The period covered by the statement.",
}


def _snake(s):
    return re.sub(r"([A-Z])", lambda m: "_" + m.group(1).lower(), s)


def _fix_group_desc(rec):
    sch = json.loads(rec["json_schema"])
    for k, v in sch["properties"].items():
        if v.get("type") == "object":
            v["description"] = GROUP_DESC_REAL.get(_snake(k), v["description"])
    rec["json_schema"] = json.dumps(sch)
    return rec


LISTS = [
    (["upi_debits", "upi_payments"], "UPI debits (narration starting UPI/)", lambda t: t.debit and t.narr.startswith("UPI/"), "debit"),
    (["atm_withdrawals", "cash_withdrawals"], "ATM withdrawals", lambda t: t.narr.startswith("ATM WDL"), "debit"),
    (["large_credits", "credits_10k_or_more"], "Credits of 10,000 or more", lambda t: t.credit >= 10000, "credit"),
    (["cheques_paid", "cheque_payments"], "Cheques paid (narration starting CHQ PAID)", lambda t: t.narr.startswith("CHQ PAID"), "debit"),
    (["sms_charges", "sms_alert_charges"], "SMS alert charges debited", lambda t: t.narr == "SMS ALERT CHARGES", "debit"),
    (["salary_credits", "salary_receipts"], "Salary credits", lambda t: t.narr.startswith("SALARY CREDIT"), "credit"),
    (["auto_debits", "ach_debits"], "ACH auto-debits (narration starting ACH D-)", lambda t: t.narr.startswith("ACH D-"), "debit"),
    (["large_debits", "debits_25k_or_more"], "Debits of 25,000 or more", lambda t: t.debit >= 25000, "debit"),
]


def _list_field(rng, txns, noise):
    """A filtered list of transactions (never the full ledger), in statement order."""
    opts = list(LISTS)
    rng.shuffle(opts)
    for names, desc, pred, side in opts:
        rows = [t for t in txns if pred(t)]
        sub = [(["date", "txn_date", "transaction_date"], "Transaction date (not the value date),", "date")]
        cand = [(["amount"], "Amount of the transaction.", "number"),
                (["balance_after", "balance", "closing_balance"], "Running balance after this transaction.", "number")]
        if noise == 0:
            cand.append((["narration", "description", "details"], "Narration exactly as printed.", "string"))
        if all(t.ref for t in rows):
            cand.append((["ref_no", "reference_number", "cheque_number"], "Cheque or reference number exactly as printed.", "string"))
        rng.shuffle(cand)
        sub += cand[:rng.randint(1, len(cand))]
        if rng.random() < 0.3:
            sub = sub[1:] or sub
        cap = 12 if any(n[0] == "narration" for n, _, _ in sub) else 25
        if len(rows) > cap:
            continue
        if not rows and rng.random() < 0.7:
            continue
        val = [{"date": t.date, "amount": t.debit if side == "debit" else t.credit, "balance_after": t.bal,
                "narration": t.narr, "ref_no": t.ref} for t in rows]
        return Field(names, desc + " in the period", "array", val, items=sub)
    return None


def generate(rng: random.Random) -> dict:
    layout = rng.choices(list(LAYOUTS), weights=[3, 3, 2, 2])[0]
    render, dfmts = LAYOUTS[layout]
    dfmt = rng.choice(dfmts)
    for _ in range(50):
        start, end, opening, txns = _gen_txns(rng)
        if _unique_extremes(txns):
            break
    bank_u, bank_t, code = rng.choice(BANKS)
    bank_print = rng.choice([bank_u, bank_t])
    city, state, _ = rng.choice(CITIES)
    acct_full = _digits(rng, rng.choice([11, 13, 14]))
    if rng.random() < 0.6:
        acct_no = rng.choice("XX*x") * rng.randint(4, 12) + (" " if rng.random() < 0.25 else "") + acct_full[-4:]
    else:
        acct_no = acct_full
    kind = rng.choice(["Savings", "Current"])
    a = dict(
        bank_print=bank_print,
        branch=f"{rng.choice(CITIES)[0]} {rng.choice(BRANCH_SUFFIX)}",
        holder=person(rng),
        joint=person(rng) if rng.random() < 0.35 else None,
        cust_id=_digits(rng, rng.choice([8, 9, 9])) if rng.random() < 0.75 else None,
        acct_no=acct_no,
        ifsc=f"{code}0{_digits(rng, 6)}",
        micr=_digits(rng, 9) if rng.random() < 0.7 else None,
        nomination=rng.choice(["Registered", "Not Registered"] + (["Opted Out"] if layout in ("amount_drcr", "passbook_pipes") else [])) if rng.random() < 0.75 else None,
        type_kind=kind,
        type_text=_acct_type_text(rng, kind, layout),
        open_date=dt.date(rng.randint(2012, 2022), rng.randint(1, 12), 1),
        addr1=f"{rng.randint(1, 999)}, {rng.choice(LAST)} {rng.choice(['Path', 'Marg', 'Road', 'Ganj', 'Nagar', 'Chowk', 'Zila'])}",
        addr2_city=city, pin=str(rng.randint(110001, 855999)),
        start=start, end=end, opening=opening,
    )
    a["addr2"] = f"{city} {a['pin']}"
    deb = [t for t in txns if t.debit]
    cre = [t for t in txns if t.credit]
    a["tot_dr"] = round(sum(t.debit for t in deb), 2)
    a["tot_cr"] = round(sum(t.credit for t in cre), 2)
    a["closing"] = txns[-1].bal
    noise = rng.choice([0.0, 0.02, 0.05, 0.08])
    context = render(rng, a, txns, dfmt, noise)

    m1 = (start.year, start.month)
    m2 = (_month_add(start, 1).year, _month_add(start, 1).month)
    one_month = (start.year, start.month) == (end.year, end.month)
    upi_dr = round(sum(t.debit for t in deb if t.narr.startswith("UPI/")), 2)
    largest_dr = max(deb, key=lambda t: t.debit)
    low = min(txns, key=lambda t: t.bal)

    g_acc = rng.choice(["account", "account_details", "account_info"])
    g_sum = rng.choice(["summary", "balances", "account_summary"])
    g_per = rng.choice(["period", "statement_period"])
    AN = "analysis"
    W = 3.5
    fields = [
        Field(["bank", "bank_name"], "Name of the bank issuing the statement, exactly as printed.", "string", bank_print),
        Field(["branch", "branch_name", "home_branch"], "Branch name exactly as printed.", "string", a["branch"]),
        Field(["account_holder", "holder_name", "customer_name"], "Primary account holder's name exactly as printed.",
              "string", a["holder"], g_acc),
        Field(["joint_holder", "second_holder"], "Joint account holder's name, if any.", "string", a["joint"], g_acc),
        Field(["nomination", "nominee_status"], "Nomination status exactly as printed.", "string", a["nomination"], g_acc),
        Field(["cust_id", "customer_id", "cif_number"], "Customer ID / CIF number as a string.", "string", a["cust_id"], g_acc),
        Field(["account_number", "account_no"], "Account number exactly as printed, including any masking characters.",
              "string", acct_no, g_acc),
        Field(["account_type", "product_type"], "Type of account.", "string", kind, g_acc),
        Field(["ifsc", "ifsc_code"], "11-character IFSC code of the branch.", "string", a["ifsc"]),
        Field(["micr", "micr_code"], "9-digit MICR code.", "string", a["micr"]),
        Field(["from_date", "start_date"], "First date of the period,", "date", start, g_per),
        Field(["end_date", "to_date"], "Last date of the period,", "date", end, g_per),
        Field(["opening_balance"], "Balance at the start of the period.", "number", opening, g_sum),
        Field(["closing_balance"], "Balance at the end of the period.", "number", a["closing"], g_sum),
        Field(["total_debits", "total_withdrawals"], "Sum of all debits in the period.", "number", a["tot_dr"], g_sum),
        Field(["total_credits", "total_deposits"], "Sum of all credits in the period.", "number", a["tot_cr"], g_sum),
        Field(["debit_count", "number_of_debits"], "Number of debit transactions.", "integer", len(deb), g_sum),
        Field(["credit_count", "number_of_credits"], "Number of credit transactions.", "integer", len(cre), g_sum),
        # analysis (computed from rows)
        Field(["upi_debit_total", "total_upi_payments"], "Sum of all UPI debits (narration starting UPI/) in the period.",
              "number", upi_dr, AN, W),
        Field(["atm_withdrawal_total", "total_atm_withdrawals"], "Sum of all ATM withdrawals in the period; 0 if none.",
              "number", round(sum(t.debit for t in deb if t.narr.startswith("ATM WDL")), 2), AN, W),
        Field(["debits_in_first_month", "first_month_debit_total"],
              "Sum of debits dated in the first calendar month of the statement period.", "number",
              round(sum(t.debit for t in deb if (t.date.year, t.date.month) == m1), 2), AN, W),
        Field(["count_large_transactions", "transactions_10k_or_more"],
              "Number of transactions (debit or credit) of 10,000 or more.", "integer",
              sum(1 for t in txns if (t.debit or t.credit) >= 10000), AN, W),
        Field(["balance_change", "net_change"], "Closing balance minus opening balance (negative if it fell).",
              "number", round(a["closing"] - opening, 2), AN, W),
        Field(["largest_debit_date", "date_of_largest_debit"], "Date of the single largest debit,", "date",
              largest_dr.date, AN, W),
        Field(["credits_in_second_month", "second_month_credit_total"],
              "Sum of credits dated in the second calendar month of the period; 0 if the period has only one month.",
              "number", 0 if one_month else round(sum(t.credit for t in cre if (t.date.year, t.date.month) == m2), 2),
              AN, W),
        Field(["non_upi_debit_total", "other_debits_total"], "Sum of all debits that are not UPI payments.", "number",
              round(a["tot_dr"] - upi_dr, 2), AN, W),
        Field(["count_large_debits", "debits_5000_or_more"], "Number of debits of 5,000 or more.", "integer",
              sum(1 for t in deb if t.debit >= 5000), AN, W),
        Field(["charges_total", "bank_charges_total"], "Sum of SMS alert charges debited in the period; 0 if none.",
              "number", round(sum(t.debit for t in deb if t.narr == "SMS ALERT CHARGES"), 2), AN, W),
        Field(["lowest_balance", "minimum_balance"], "Lowest running balance after any transaction in the period.",
              "number", low.bal, AN, W),
        Field(["lowest_balance_date", "date_of_minimum_balance"],
              "Date of the transaction after which the balance was lowest,", "date", low.date, AN, W),
        Field(["largest_credit", "biggest_credit_amount"], "Amount of the single largest credit.", "number",
              max(t.credit for t in cre), AN, W),
        # extra (unseen-concept) analysis fields for generalisation
        Field(["largest_debit_amount", "biggest_debit"], "Amount of the single largest debit.", "number",
              largest_dr.debit, AN, 1.0),
        Field(["upi_debit_count", "number_of_upi_payments"], "Number of UPI debits (narration starting UPI/).",
              "integer", sum(1 for t in deb if t.narr.startswith("UPI/")), AN, 1.0),
        Field(["cheques_paid_count", "number_of_cheques_paid"], "Number of cheques paid (narration starting CHQ PAID).",
              "integer", sum(1 for t in deb if t.narr.startswith("CHQ PAID")), AN, 1.0),
        Field(["auto_debit_total", "ach_debit_total"], "Sum of all ACH auto-debits (narration starting ACH D-); 0 if none.",
              "number", round(sum(t.debit for t in deb if t.narr.startswith("ACH D-")), 2), AN, 1.0),
        Field(["interest_credited", "interest_total"], "Total interest credited in the period (narration starting INT.PD); 0 if none.",
              "number", round(sum(t.credit for t in cre if t.narr.startswith("INT.PD")), 2), AN, 1.0),
        Field(["salary_credits_total", "total_salary_received"], "Sum of all salary credits in the period; 0 if none.",
              "number", round(sum(t.credit for t in cre if t.narr.startswith("SALARY CREDIT")), 2), AN, 1.0),
        Field(["highest_balance", "maximum_balance"], "Highest running balance after any transaction in the period.",
              "number", max(t.bal for t in txns), AN, 0.7),
    ]
    must = None
    if rng.random() < 0.4:
        arr = _list_field(rng, txns, noise)
        if arr is not None:
            fields.append(arr)
            must = [arr.names[0]]
    if rng.random() < 0.75:
        n_min, n_max = 11, 14
    else:
        n_min, n_max = 4, 10
    rec = build_record(fields, rng, context=context, question=rng.choice(QUESTIONS), source_category="statement",
                       layout=layout, n_min=n_min, n_max=n_max, must=must)
    return _fix_group_desc(rec)


if __name__ == "__main__":
    import sys
    r = generate(random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
    print(r["context"][:3000])
    print("...")
    print(r["context"][-800:])
    print(r["layout"], r["question"])
    print(json.dumps(json.loads(r["json_schema"]), indent=1)[:1500])
    print(r["ground_truth"])
