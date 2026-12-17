"""Shared helpers for synthetic SOB-style record generation.

A generator builds a document (context text) plus a list of Field objects whose
`value` is computed by code from the same underlying data. `build_record` then
turns a random subset of fields into a JSON schema + ground truth that mirror
the practice set's conventions (naming styles, nesting, description suffixes).
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
from dataclasses import dataclass, field

NULL_SUFFIX = "Use null if the document does not state it."
SUFFIX = {
    "number": "Give a JSON number without currency symbols, units or thousands separators. " + NULL_SUFFIX,
    "integer": "Give a JSON integer. " + NULL_SUFFIX,
    "date": "ISO 8601 (YYYY-MM-DD). " + NULL_SUFFIX,
    "string": NULL_SUFFIX,
    "boolean": NULL_SUFFIX,
}


@dataclass
class Field:
    """One answerable concept.

    names: candidate snake_case names (synonyms); one is picked per record.
    desc:  description WITHOUT the type suffix. For dates, end it with a comma
           context like "Invoice date in" / "Date of the call," — the suffix
           "ISO 8601 (YYYY-MM-DD). ..." is appended after a space.
    kind:  number | integer | string | date | boolean
    value: the correct answer (None => null). Dates as datetime.date or ISO str.
    group: optional group key (e.g. "analysis", "summary", "account_details");
           grouped fields may be nested under an object or flattened with prefix.
    """
    names: list[str]
    desc: str
    kind: str
    value: object
    group: str | None = None
    weight: float = 1.0  # sampling weight
    # kind == "array": list of objects. `items` = [(names, desc, kind), ...] describing each object's fields;
    # `value` = list of dicts keyed by each item field's names[0], in DOCUMENT ORDER. Empty list if none.
    items: list | None = None


GROUP_DESC = {
    "analysis": ["Figures worked out from the document.", "Values computed from the line items.",
                 "Figures worked out from the whole thread.", "Figures worked out from the transaction rows.",
                 "Figures worked out from the call."],
    "computed_figures": ["Figures worked out from the document.", "Figures worked out from the transaction rows.",
                         "Figures worked out from the whole thread.", "Figures worked out from the call."],
    "summary": ["Totals for the statement period.", "Account summary figures."],
    "account_summary": ["Totals for the statement period."],
    "account_details": ["Details of the account."],
    "account_info": ["Details of the account."],
    "bank_details": ["Seller's bank details."],
    "seller": ["Details of the seller."],
    "buyer": ["Details of the buyer (billed to)."],
    "ship_to": ["Details of the consignee (shipped to)."],
    "customer": ["Details of the customer."],
    "contact": ["Buyer's contact details."],
}


def camel(s: str) -> str:
    parts = s.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def num(x):
    """Round to 2 dp; return int when integral (matches practice ground truth style)."""
    if x is None:
        return None
    x = round(float(x) + 0.0, 2)
    return int(x) if x == int(x) else x


def iso(d):
    if d is None:
        return None
    return d.isoformat() if isinstance(d, (dt.date, dt.datetime)) else d


def inr(x: float, decimals: int = 2) -> str:
    """Indian digit grouping: 1234567.8 -> 12,34,567.80"""
    neg = x < 0
    x = abs(x)
    s = f"{x:.{decimals}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
        whole = head + "," + tail
    out = whole + ("." + frac if decimals else "")
    return ("-" if neg else "") + out


def intl(x: float, decimals: int = 2) -> str:
    return f"{x:,.{decimals}f}"


DATE_FMTS = ["%d %B %Y", "%d-%b-%Y", "%d/%m/%Y", "%d.%m.%Y", "%b %d, %Y", "%d %b %Y", "%d-%m-%Y"]


def fmt_date(d: dt.date, rng: random.Random, fmt: str | None = None) -> str:
    f = fmt or rng.choice(DATE_FMTS)
    s = d.strftime(f)
    if rng.random() < 0.3 and f == "%d %B %Y":
        s = s.lstrip("0")
    return s


def _leaf(kind, desc, val):
    f = Field(["x"], desc, kind, val)
    return _schema_for(f, "x")


def _array_schema(f: Field, rng, cname) -> tuple[dict, object]:
    keys = [(rng.choice(names), names[0], d, k) for names, d, k in f.items]
    props, order = {}, []
    for key, canon, d, k in keys:
        sch, _ = _leaf(k, d, None)
        props[cname(key)] = sch
        order.append((cname(key), canon, k, d))
    vals = []
    for obj in f.value or []:
        o = {}
        for key, canon, k, d in order:
            o[key] = _leaf(k, d, obj.get(canon))[1]
        vals.append(o)
    desc = f.desc.rstrip()
    if not desc.endswith("."):
        desc += "."
    desc += " List them in the order they appear in the document; empty list if none."
    return {"type": "array", "description": desc,
            "items": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}, vals


def _schema_for(f: Field, name: str) -> tuple[dict, object]:
    t = {"number": "number", "integer": "integer", "string": "string", "date": "string", "boolean": "boolean"}[f.kind]
    desc = f.desc.rstrip()
    if f.kind == "date":
        desc = desc + " " + SUFFIX["date"]
    else:
        if not desc.endswith("."):
            desc += "."
        desc = desc + " " + SUFFIX[f.kind]
    val = f.value
    if f.kind == "date":
        val = iso(val)
    elif f.kind == "number":
        val = num(val)
    elif f.kind == "integer":
        val = None if val is None else int(val)
    return {"type": [t, "null"], "description": desc}, val


def build_record(fields: list[Field], rng: random.Random, *, context: str, question: str,
                 source_category: str, layout: str, n_min: int = 4, n_max: int = 13,
                 must: list[str] | None = None) -> dict:
    """Sample fields, assign names/nesting, return a practice-set style record."""
    style = rng.choice(["snake", "camel"])
    k = rng.randint(n_min, min(n_max, len(fields)))
    pool = list(fields)
    chosen = []
    if must:
        for f in pool:
            if f.names[0] in must and f not in chosen:
                chosen.append(f)
    rest = [f for f in pool if f not in chosen]
    weights = [f.weight for f in rest]
    while len(chosen) < k and rest:
        f = rng.choices(rest, weights=weights)[0]
        i = rest.index(f)
        rest.pop(i)
        weights.pop(i)
        chosen.append(f)
    rng.shuffle(chosen)

    # per-group mode: nested object, flattened with prefix, or no prefix
    group_mode = {}
    group_name = {}
    for f in chosen:
        if f.group and f.group not in group_mode:
            group_mode[f.group] = rng.choices(["nest", "prefix", "plain"], weights=[4, 4, 2])[0]
            alt = {"analysis": ["analysis", "computed_figures"], "computed_figures": ["computed_figures", "analysis"],
                   "summary": ["summary", "account_summary"], "account_details": ["account_details", "account_info"]}
            group_name[f.group] = rng.choice(alt.get(f.group, [f.group]))

    cname = (lambda s: s) if style == "snake" else camel
    props, gt, nested = {}, {}, {}
    used = set()
    for f in chosen:
        base = rng.choice(f.names)
        sch, val = _array_schema(f, rng, cname) if f.kind == "array" else _schema_for(f, base)
        g = f.group
        if g and group_mode[g] == "nest":
            gname = cname(group_name[g])
            nested.setdefault(gname, (g, {}, {}))
            _, gp, gg = nested[gname]
            key = cname(base)
            if key in gp:
                continue
            gp[key] = sch
            gg[key] = val
            if gname not in props:
                props[gname] = None  # placeholder to keep order
            continue
        key = cname(f"{group_name[g]}_{base}") if g and group_mode[g] == "prefix" else cname(base)
        if key in used:
            continue
        used.add(key)
        props[key] = sch
        gt[key] = val

    final_props, final_gt = {}, {}
    for key, sch in props.items():
        if sch is None:
            g, gp, gg = nested[key]
            final_props[key] = {"type": "object", "description": rng.choice(GROUP_DESC.get(g, ["Details."])),
                                "properties": gp, "required": list(gp), "additionalProperties": False}
            final_gt[key] = gg
        else:
            final_props[key] = sch
            final_gt[key] = gt[key]
    schema = {"type": "object", "properties": final_props, "required": list(final_props), "additionalProperties": False}
    n_leaf = sum(len(v["properties"]) if v.get("type") == "object" else 1 for v in final_props.values())
    has_array = any(v.get("type") == "array" or any(c.get("type") == "array" for c in (v.get("properties") or {}).values())
                    for v in final_props.values())
    return {
        "context": context,
        "question": question,
        "json_schema": json.dumps(schema),
        "ground_truth": json.dumps(final_gt, ensure_ascii=False),
        "source_category": source_category,
        "layout": layout,
        "schema_complexity": "hard" if (n_leaf >= 7 or nested or has_array) else "medium",
    }


# ---------- shared vocab ----------
FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Arjun", "Kabir", "Rahul", "Siddharth", "Karan", "Ananya",
         "Diya", "Isha", "Kavya", "Meera", "Priya", "Riya", "Sneha", "Pooja", "Neha", "Bhavini", "Oni", "Radha",
         "Lakshmi", "Venkat", "Suresh", "Ramesh", "Farhan", "Imran", "Zoya", "Harpreet", "Gurpreet", "Joseph",
         "Thomas", "Anil", "Sunita", "Deepak", "Manoj", "Nikhil", "Tanvi", "Shalini", "Prakash", "Gopal", "Russell"]
LAST = ["Sharma", "Verma", "Iyer", "Nair", "Reddy", "Rao", "Patel", "Shah", "Mehta", "Gupta", "Agarwal", "Agrawal",
        "Jain", "Kapoor", "Khanna", "Malhotra", "Bose", "Das", "Mukherjee", "Banerjee", "Chatterjee", "Pillai",
        "Menon", "Kulkarni", "Deshpande", "Joshi", "Singh", "Gill", "Khan", "Qureshi", "D'Souza", "Fernandes",
        "Balay", "Dada", "Jindal", "Khaitan", "Chopra", "Saxena", "Tiwari", "Mishra"]
COMPANY_A = ["Mahalaxmi", "Jindal", "Khaitan", "Bharat", "Shree Ganesh", "Sai Krishna", "Modi", "Lakshmi",
             "Vardhman", "Om Sai", "Annapurna", "Sunrise", "Kaveri", "Narmada", "Godavari", "Brightline",
             "Rasmun", "Trident", "Sterling", "Apex", "Nova", "Zenith", "Pinnacle", "Orient", "Everest",
             "Silverline", "Bluestone", "Greenfield", "Sahyadri", "Deccan", "Coromandel", "Malabar", "Indus"]
COMPANY_B = ["Cements", "Dyes", "Textiles", "Technologies", "Developers", "Constructions", "Traders", "Enterprises",
             "Industries", "Pharma", "Foods", "Polymers", "Steels", "Electricals", "Logistics", "Agro", "Chemicals",
             "Engineering", "Infra", "Distributors", "Supplies", "Solutions", "Exports", "Hardware"]
COMPANY_C = ["Pvt Ltd", "Ltd", "Private Limited", "LLP", "& Co", "", "Industries", "Traders"]
# (city, state, state_code)
CITIES = [("Bengaluru", "Karnataka", "29"), ("Mysuru", "Karnataka", "29"), ("Chennai", "Tamil Nadu", "33"),
          ("Coimbatore", "Tamil Nadu", "33"), ("Hyderabad", "Telangana", "36"), ("Warangal", "Telangana", "36"),
          ("Mumbai", "Maharashtra", "27"), ("Pune", "Maharashtra", "27"), ("Nagpur", "Maharashtra", "27"),
          ("Ahmedabad", "Gujarat", "24"), ("Surat", "Gujarat", "24"), ("Kochi", "Kerala", "32"),
          ("Thiruvananthapuram", "Kerala", "32"), ("Kolkata", "West Bengal", "19"), ("New Delhi", "Delhi", "07"),
          ("Jaipur", "Rajasthan", "08"), ("Lucknow", "Uttar Pradesh", "09"), ("Noida", "Uttar Pradesh", "09"),
          ("Amritsar", "Punjab", "03"), ("Ludhiana", "Punjab", "03"), ("Bhopal", "Madhya Pradesh", "23"),
          ("Indore", "Madhya Pradesh", "23"), ("Visakhapatnam", "Andhra Pradesh", "37"), ("Patna", "Bihar", "10"),
          ("Bhubaneswar", "Odisha", "21"), ("Guwahati", "Assam", "18"), ("Chandigarh", "Chandigarh", "04"),
          ("Gurugram", "Haryana", "06"), ("Dehradun", "Uttarakhand", "05"), ("Panaji", "Goa", "30")]
STREETS = ["MG Road", "Station Road", "Main Road", "Ring Road", "Nehru Nagar", "Gandhi Marg", "Raghavan Path",
           "Barad Path", "Industrial Area Phase 2", "Sector 18", "12th Main, Indiranagar", "Anna Salai",
           "Park Street", "Linking Road", "Civil Lines", "Banjara Hills Road No. 3", "SG Highway", "Hosur Road"]
# (description, hsn, uom, typical unit price range, typical gst rate)
ITEMS = [
    ("Packaged Drinking Water 1L (Case of 12)", "2201", "Box", (120, 200), 18),
    ("GST Return Filing & Compliance (Monthly)", "998231", "Month", (2000, 6000), 18),
    ("Silent Diesel Generator Set 62.5kVA CPCB IV+", "8502", "Nos", (500000, 900000), 18),
    ("Contract Manpower Supply Semi-Skilled", "998519", "Month", (12000, 22000), 18),
    ("A4 Copier Paper 75 GSM 500 Sheets", "4802", "Ream", (220, 320), 12),
    ("LED Batten 20W 4 ft", "9405", "Nos", (150, 260), 18),
    ("Green Cardamom 7mm Bold", "0908", "Kg", (1800, 3000), 5),
    ("White Cement Based Wall Putty 40kg", "3214", "Bag", (650, 950), 18),
    ("Electrical Wiring Installation Work for Office Premises", "995461", "Job", (60000, 180000), 18),
    ("Sterile Latex Surgical Gloves Size 7.5", "4015", "Pair", (20, 45), 12),
    ("Induction Motor Rewinding 10HP", "998717", "Job", (6000, 12000), 18),
    ("Glyphosate 41% SL Herbicide", "3808", "Ltr", (350, 550), 18),
    ("IV Cannula 20G with Injection Port", "9018", "Nos", (18, 40), 12),
    ("Turmeric Powder Curcumin 3%", "0910", "Kg", (180, 320), 5),
    ("Legal Consultation & Agreement Drafting", "998213", "Hrs", (2500, 6000), 18),
    ("Distribution Transformer Oil Cooled 250kVA", "8504", "Nos", (150000, 260000), 18),
    ("Pneumatic Cylinder 50mm Bore x 100mm Stroke", "8412", "Nos", (2500, 4500), 18),
    ("TMT Steel Bars Fe500D 12mm", "7214", "MT", (52000, 64000), 18),
    ("OPC Cement 53 Grade 50kg", "2523", "Bag", (340, 430), 28),
    ("Basmati Rice 1121 Steam", "1006", "Qtl", (7500, 9800), 5),
    ("Cotton Yarn 40s Combed", "5205", "Kg", (260, 340), 5),
    ("HDPE Pipe 110mm PN6", "3917", "Mtr", (280, 420), 18),
    ("Split Air Conditioner 1.5 Ton 5 Star Inverter", "8415", "Nos", (38000, 52000), 28),
    ("Laptop Intel Core i5 16GB 512GB SSD", "8471", "Nos", (52000, 72000), 18),
    ("Annual Maintenance Contract - CCTV", "998713", "Year", (15000, 45000), 18),
    ("Industrial Safety Helmet ISI Marked", "6506", "Nos", (120, 260), 18),
    ("Corrugated Shipping Box 5 Ply", "4819", "Nos", (25, 65), 12),
    ("Sunflower Refined Oil 15L Tin", "1512", "Tin", (1700, 2300), 5),
    ("Freight Charges - Road Transport", "996511", "Trip", (8000, 35000), 12),
    ("Paracetamol 500mg Tablets (Strip of 10)", "3004", "Strip", (10, 25), 12),
    ("Ceramic Floor Tiles 600x600mm", "6907", "Box", (650, 1100), 18),
    ("Ball Bearing 6205 ZZ", "8482", "Nos", (90, 180), 18),
    ("Hotel Accommodation - Deluxe Room", "996311", "Night", (3500, 9000), 12),
    ("Wheat Flour Chakki Atta 50kg", "1101", "Bag", (1500, 1900), 0),
    ("Printed Polyester Saree", "5407", "Pcs", (450, 1200), 5),
    ("Lithium Ion Battery 48V 100Ah", "8507", "Nos", (65000, 95000), 18),
    ("Software Development Services", "998314", "Hrs", (1200, 3500), 18),
    ("Diesel (High Speed)", "2710", "Ltr", (88, 96), 0),
    ("Fresh Vegetables Assorted", "0709", "Kg", (25, 80), 0),
    ("Rubber Conveyor Belt 800mm", "4010", "Mtr", (2200, 3800), 18),
]
GST_RATES = [0, 5, 12, 18, 28]


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def company(rng):
    return " ".join(x for x in [rng.choice(COMPANY_A), rng.choice(COMPANY_B), rng.choice(COMPANY_C)] if x)


def phone(rng):
    return f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"


def gstin(rng, state_code):
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan = "".join(rng.choice(L) for _ in range(5)) + f"{rng.randint(1000, 9999)}" + rng.choice(L)
    return f"{state_code}{pan}{rng.randint(1, 9)}Z{rng.choice(L + '0123456789')}"


def ifsc(rng, bank_code="HDFC"):
    return f"{bank_code}0{rng.randint(0, 999999):06d}"


def rand_date(rng, start=dt.date(2025, 4, 1), end=dt.date(2026, 12, 31)):
    return start + dt.timedelta(days=rng.randint(0, (end - start).days))


def ocr_noise(text: str, rng: random.Random, p: float = 0.03) -> str:
    """Light OCR-like noise: random line splits inside table rows, doubled spaces."""
    out = []
    for line in text.split("\n"):
        if len(line) > 40 and rng.random() < p * 4:
            cut = rng.randint(15, len(line) - 10)
            sp = line.rfind(" ", 0, cut)
            if sp > 5:
                out.append(line[:sp])
                out.append(line[sp + 1:])
                continue
        out.append(line)
    return "\n".join(out)
