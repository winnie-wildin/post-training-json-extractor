"""Synthetic Indian salary slips (OCR-text style) with computed ground truth."""
from __future__ import annotations

import calendar
import datetime as dt
import json
import random

from .common import (CITIES, Field, build_record, company, fmt_date, inr, intl, num, ocr_noise, person)

QUESTIONS = [
    "Extract the salary slip details according to the schema.",
    "Read this payslip and fill in the requested fields.",
    "Pull the employee, earnings and deduction figures from this pay slip.",
    "Fill in the schema using this salary slip.",
    "What are the key figures on this payslip? Return them using the schema.",
    "Extract the requested payslip fields and computed figures.",
]
DESIGNATIONS = ["Software Engineer", "Senior Software Engineer", "Associate", "Sales Executive", "Accountant",
                "HR Executive", "Operations Manager", "Data Analyst", "Team Lead", "Customer Support Associate",
                "Field Technician", "Store Manager", "Business Analyst", "QA Engineer", "Production Supervisor"]
DEPTS = ["Engineering", "Sales", "Finance", "Human Resources", "Operations", "Customer Support", "Production",
         "Marketing", "IT", "Administration", "Quality"]
BANKS = ["HDFC Bank", "ICICI Bank", "State Bank of India", "Axis Bank", "Kotak Mahindra Bank", "Canara Bank"]
EARN = [("Basic", "basic"), ("House Rent Allowance", "hra"), ("Special Allowance", "special_allowance"),
        ("Conveyance Allowance", "conveyance"), ("Medical Allowance", "medical"), ("Overtime", "overtime"),
        ("Performance Bonus", "bonus"), ("Leave Travel Allowance", "lta")]
EARN_ALIAS = {"Basic": ["Basic", "Basic Salary", "Basic Pay"], "House Rent Allowance": ["House Rent Allowance", "HRA"],
              "Special Allowance": ["Special Allowance", "Spl. Allowance"],
              "Conveyance Allowance": ["Conveyance Allowance", "Conveyance"],
              "Medical Allowance": ["Medical Allowance", "Medical"], "Overtime": ["Overtime", "OT Earnings"],
              "Performance Bonus": ["Performance Bonus", "Bonus"], "Leave Travel Allowance": ["LTA", "Leave Travel Allowance"]}
DED_ALIAS = {"Provident Fund": ["Provident Fund", "PF", "EPF"], "Professional Tax": ["Professional Tax", "PT", "Prof. Tax"],
             "Income Tax": ["Income Tax", "TDS", "Income Tax (TDS)"], "ESI": ["ESI", "ESIC"],
             "Loan Recovery": ["Loan Recovery", "Salary Advance Recovery"], "Canteen": ["Canteen", "Food Coupons"],
             "Labour Welfare Fund": ["Labour Welfare Fund", "LWF"]}


def _r(x):
    return round(x + 1e-9)


def _make(rng):
    days = None
    y, m = rng.choice([2025, 2026]), rng.randint(1, 12)
    days = calendar.monthrange(y, m)[1]
    lop = rng.choices([0, 0, 0, 1, 2, 3, 4], k=1)[0]
    paid = days - lop
    gross_full = rng.choice([rng.randint(12, 30), rng.randint(30, 90), rng.randint(90, 350)]) * 1000
    basic_pct = rng.choice([0.4, 0.45, 0.5])
    full = {"Basic": _r(gross_full * basic_pct)}
    full["House Rent Allowance"] = _r(full["Basic"] * rng.choice([0.4, 0.5]))
    if rng.random() < 0.7:
        full["Conveyance Allowance"] = rng.choice([1600, 1920, 2000, 3000])
    if rng.random() < 0.5:
        full["Medical Allowance"] = rng.choice([1250, 1500, 2000])
    if rng.random() < 0.25:
        full["Leave Travel Allowance"] = _r(full["Basic"] * 0.1)
    rest = gross_full - sum(full.values())
    full["Special Allowance"] = max(rest, 500)
    earned = {k: _r(v * paid / days) for k, v in full.items()}
    if rng.random() < 0.25:
        earned["Overtime"] = full["Overtime"] = rng.randint(5, 60) * 100
    if rng.random() < 0.2:
        earned["Performance Bonus"] = full["Performance Bonus"] = rng.randint(2, 40) * 500
    order = [n for n, _ in EARN if n in earned]
    gross = sum(earned.values())
    ded = {}
    pf_base = earned["Basic"]
    ded["Provident Fund"] = 1800 if (pf_base > 15000 and rng.random() < 0.5) else _r(pf_base * 0.12)
    ded["Professional Tax"] = rng.choice([200, 200, 200, 150, 0]) if gross > 15000 else 0
    if gross <= 21000:
        ded["ESI"] = _r(gross * 0.0075)
    if gross > 60000:
        ded["Income Tax"] = _r(gross * rng.uniform(0.05, 0.18))
    if rng.random() < 0.2:
        ded["Loan Recovery"] = rng.randint(2, 30) * 500
    if rng.random() < 0.15:
        ded["Canteen"] = rng.randint(4, 20) * 50
    if rng.random() < 0.1:
        ded["Labour Welfare Fund"] = rng.choice([12, 20, 25])
    ded = {k: v for k, v in ded.items() if v}
    tot_ded = sum(ded.values())
    city = rng.choice(CITIES)[0]
    emp = dict(name=person(rng), id=f"{rng.choice(['EMP', 'E', 'IN', ''])}{rng.randint(1000, 99999)}",
               desig=rng.choice(DESIGNATIONS), dept=rng.choice(DEPTS),
               doj=dt.date(rng.randint(2012, y - 1), rng.randint(1, 12), rng.randint(1, 28)),
               pan="".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + f"{rng.randint(1000, 9999)}" + rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ"),
               uan=f"10{rng.randint(10**9, 10**10 - 1)}" if rng.random() < 0.8 else None,
               bank=rng.choice(BANKS), acct="X" * rng.randint(4, 8) + f"{rng.randint(1000, 9999)}",
               location=city)
    pay_date = dt.date(y, m, days) if rng.random() < 0.5 else (dt.date(y, m, 1) + dt.timedelta(days=days + rng.randint(0, 6)))
    return dict(y=y, m=m, days=days, lop=lop, paid=paid, full=full, earned=earned, order=order, ded=ded,
                gross=gross, tot_ded=tot_ded, net=gross - tot_ded, emp=emp, co=company(rng),
                co_city=city, pay_date=pay_date, employer_pf=ded["Provident Fund"])


def _money(x, rng, style):
    return inr(x) if style == "inr" else (intl(x) if style == "intl" else (inr(x, 0) if x == int(x) else inr(x)))


def _render(p, rng, layout):
    style = rng.choice(["inr", "intl", "plain"])
    M = lambda x: _money(x, rng, style)
    e = p["emp"]
    month = f"{calendar.month_name[p['m']]} {p['y']}" if rng.random() < 0.6 else f"{calendar.month_abbr[p['m']]}-{p['y']}"
    show_totals = rng.random() < 0.6   # if False the model must add the components up itself
    show_net = show_totals or rng.random() < 0.5
    ealias = {k: rng.choice(EARN_ALIAS[k]) for k in p["earned"]}
    dalias = {k: rng.choice(DED_ALIAS[k]) for k in p["ded"]}
    L = [p["co"], f"{p['co_city']}", "", rng.choice(["SALARY SLIP", "Payslip", "PAY SLIP"]) + f" for the month of {month}", ""]
    hdr = [("Employee Name", e["name"]), ("Employee ID", e["id"]), ("Designation", e["desig"]), ("Department", e["dept"]),
           ("Date of Joining", fmt_date(e["doj"], rng)), ("PAN", e["pan"]), ("UAN", e["uan"]),
           ("Bank", e["bank"]), ("Bank A/c No", e["acct"]), ("Location", e["location"]),
           ("Days in Month", str(p["days"])), ("Paid Days", str(p["paid"])), ("LOP Days", str(p["lop"])),
           ("Pay Date", fmt_date(p["pay_date"], rng))]
    hdr = [(k, v) for k, v in hdr if v is not None and not (k == "LOP Days" and p["lop"] == 0 and rng.random() < 0.5)]
    if layout == "two_col":
        for i in range(0, len(hdr), 2):
            row = "    ".join(f"{k}: {v}" for k, v in hdr[i:i + 2])
            L.append(row)
        L += ["", f"{'Earnings':<28}{'Amount':>12}    {'Deductions':<24}{'Amount':>12}"]
        er = [(ealias[k], p["earned"][k]) for k in p["order"]]
        dr = [(dalias[k], v) for k, v in p["ded"].items()]
        for i in range(max(len(er), len(dr))):
            a = f"{er[i][0]:<28}{M(er[i][1]):>12}" if i < len(er) else " " * 40
            b = f"    {dr[i][0]:<24}{M(dr[i][1]):>12}" if i < len(dr) else ""
            L.append(a + b)
        if show_totals:
            L.append(f"{'Gross Earnings':<28}{M(p['gross']):>12}    {'Total Deductions':<24}{M(p['tot_ded']):>12}")
    elif layout == "rate_earned":
        for k, v in hdr:
            L.append(f"{k:<18}: {v}")
        L += ["", f"{'Component':<26}{'Rate':>12}{'Earned':>12}"]
        for k in p["order"]:
            L.append(f"{ealias[k]:<26}{M(p['full'][k]):>12}{M(p['earned'][k]):>12}")
        if show_totals:
            L.append(f"{'Total Earnings':<26}{M(sum(p['full'].values())):>12}{M(p['gross']):>12}")
        L += ["", "Deductions"]
        for k, v in p["ded"].items():
            L.append(f"{dalias[k]:<26}{M(v):>12}")
        if show_totals:
            L.append(f"{'Total Deductions':<26}{M(p['tot_ded']):>12}")
    else:  # kv_list
        for k, v in hdr:
            L.append(f"{k} - {v}")
        L += ["", "EARNINGS"]
        for k in p["order"]:
            L.append(f"  {ealias[k]} | {M(p['earned'][k])}")
        if show_totals:
            L.append(f"  Gross Salary | {M(p['gross'])}")
        L += ["DEDUCTIONS"]
        for k, v in p["ded"].items():
            L.append(f"  {dalias[k]} | {M(v)}")
        if show_totals:
            L.append(f"  Total Deductions | {M(p['tot_ded'])}")
    if show_net:
        L += ["", f"{rng.choice(['Net Pay', 'Net Salary', 'Take Home', 'NET PAYABLE'])}: {('Rs. ' if rng.random() < 0.5 else '')}{M(p['net'])}"]
    if rng.random() < 0.4:
        L.append(f"Employer PF Contribution: {M(p['employer_pf'])}")
    L += ["", "This is a computer generated payslip and does not require a signature."]
    return ocr_noise("\n".join(L), rng, rng.choice([0.0, 0.02, 0.05])), ealias, dalias, show_net


def generate(rng: random.Random) -> dict:
    layout = rng.choice(["two_col", "rate_earned", "kv_list"])
    p = _make(rng)
    text, ealias, dalias, show_net = _render(p, rng, layout)
    e = p["emp"]
    ER, D = p["earned"], p["ded"]
    g = lambda k: ER.get(k)
    allow = p["gross"] - ER["Basic"]
    F = [
        Field(["employee_name", "name"], "Full name of the employee.", "string", e["name"], group="employee", weight=1.5),
        Field(["employee_id", "emp_id"], "Employee ID or code.", "string", e["id"], group="employee"),
        Field(["designation", "job_title"], "Employee's designation.", "string", e["desig"], group="employee"),
        Field(["department"], "Department of the employee.", "string", e["dept"], group="employee"),
        Field(["pan", "pan_number"], "Employee PAN.", "string", e["pan"], group="employee", weight=0.6),
        Field(["uan", "uan_number"], "Universal Account Number (PF).", "string", e["uan"], group="employee", weight=0.6),
        Field(["date_of_joining", "joining_date"], "Employee's date of joining in", "date", e["doj"], group="employee", weight=0.7),
        Field(["employer_name", "company_name"], "Name of the employer.", "string", p["co"], weight=1.0),
        Field(["pay_period", "salary_month"], "Month and year the slip is for, as written (e.g. 'March 2026').", "string",
              f"{calendar.month_name[p['m']]} {p['y']}", weight=0.8),
        Field(["pay_month_number", "month_number"], "Calendar month number (1-12) of the pay period.", "integer", p["m"], weight=0.6),
        Field(["days_in_month", "total_days"], "Total days in the pay month.", "integer", p["days"], group="attendance"),
        Field(["paid_days", "days_paid"], "Number of paid days.", "integer", p["paid"], group="attendance", weight=1.3),
        Field(["lop_days", "loss_of_pay_days"], "Loss-of-pay days (0 if none).", "integer", p["lop"], group="attendance", weight=1.3),
        Field(["basic", "basic_salary"], "Basic pay earned this month.", "number", g("Basic"), group="earnings", weight=1.3),
        Field(["hra", "house_rent_allowance"], "House rent allowance earned this month.", "number", g("House Rent Allowance"), group="earnings"),
        Field(["special_allowance"], "Special allowance earned this month.", "number", g("Special Allowance"), group="earnings"),
        Field(["conveyance_allowance", "conveyance"], "Conveyance allowance earned this month.", "number", g("Conveyance Allowance"), group="earnings", weight=0.7),
        Field(["overtime", "overtime_pay"], "Overtime earnings this month.", "number", g("Overtime"), group="earnings", weight=0.6),
        Field(["provident_fund", "pf_deduction"], "Employee provident fund deduction.", "number", D.get("Provident Fund"), group="deductions", weight=1.3),
        Field(["professional_tax"], "Professional tax deducted.", "number", D.get("Professional Tax"), group="deductions"),
        Field(["income_tax", "tds"], "Income tax (TDS) deducted.", "number", D.get("Income Tax"), group="deductions"),
        Field(["esi", "esi_deduction"], "Employee ESI deduction.", "number", D.get("ESI"), group="deductions", weight=0.7),
        # computed
        Field(["gross_earnings", "gross_salary", "total_earnings"], "Total of all earnings this month.", "number", p["gross"], group="analysis", weight=3.0),
        Field(["total_deductions"], "Total of all deductions this month.", "number", p["tot_ded"], group="analysis", weight=3.0),
        Field(["net_pay", "net_salary", "take_home_pay"], "Net pay = gross earnings minus total deductions.", "number", p["net"], group="analysis", weight=3.0),
        Field(["total_allowances", "allowances_excluding_basic"], "Sum of all earnings except basic pay.", "number", allow, group="analysis", weight=2.0),
        Field(["number_of_earning_components", "earning_component_count"], "How many earning components are listed.", "integer", len(ER), group="analysis", weight=1.2),
        Field(["number_of_deductions", "deduction_count"], "How many deduction components are listed.", "integer", len(D), group="analysis", weight=1.2),
        Field(["largest_deduction_name", "biggest_deduction"], "Name of the largest deduction, as written on the slip.", "string",
              dalias[max(D, key=D.get)], group="analysis", weight=1.5),
        Field(["annualised_gross", "annual_gross_estimate"], "Gross earnings this month multiplied by 12.", "number", p["gross"] * 12, group="analysis", weight=1.2),
        Field(["salary_lost_to_lop", "lop_deduction_amount"], "Earnings lost to loss-of-pay days (full-month rate total minus earned total, excluding overtime and bonus).", "number",
              sum(p["full"][k] for k in p["full"] if k not in ("Overtime", "Performance Bonus")) - sum(ER[k] for k in ER if k not in ("Overtime", "Performance Bonus")),
              group="analysis", weight=0.8 if layout == "rate_earned" else 0.0),
        Field(["deductions_percent_of_gross"], "Total deductions as a percentage of gross earnings, rounded to 2 decimals.", "number",
              round(100 * p["tot_ded"] / p["gross"], 2), group="analysis", weight=0.8),
    ]
    F = [f for f in F if f.weight > 0]
    must = []
    if rng.random() < 0.4:
        lst = rng.choice(["earnings", "deductions"])
        if lst == "earnings":
            F.append(Field(["earnings_list", "earning_components"], "Each earning component on the slip.", "array",
                           [{"component": ealias[k], "amount": num(ER[k])} for k in p["order"]],
                           items=[(["component", "name"], "Component name as written.", "string"),
                                  (["amount"], "Amount earned this month.", "number")]))
            must.append("earnings_list")
        else:
            F.append(Field(["deductions_list", "deduction_items"], "Each deduction on the slip.", "array",
                           [{"component": dalias[k], "amount": num(v)} for k, v in D.items()],
                           items=[(["component", "name"], "Deduction name as written.", "string"),
                                  (["amount"], "Amount deducted.", "number")]))
            must.append("deductions_list")
    if rng.random() < 0.7:
        must.append(rng.choice(["gross_earnings", "net_pay", "total_deductions"]))
    rec = build_record(F, rng, context=text, question=rng.choice(QUESTIONS), source_category="payslip",
                       layout=layout, n_min=6, n_max=13, must=must)
    return rec


if __name__ == "__main__":
    r = generate(random.Random(3))
    print(r["context"]); print(r["json_schema"][:600]); print(r["ground_truth"])
