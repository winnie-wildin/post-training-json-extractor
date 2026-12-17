"""Synthetic GST invoice records (source_category="invoice").

generate(rng) -> one practice-set style record. All answers are computed from the
same data that is rendered into the OCR-like context text.

Layouts: classic_gst, ledger_long, modern (seen in practice data) and
split_tax, itemised_kv (new, for generalisation).
"""
from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import dataclass

from gen.common import (CITIES, ITEMS, STREETS, Field, build_record, camel, company, fmt_date, gstin, ifsc, inr,
                        intl, ocr_noise, person, phone)
from gen.common import _array_schema, _schema_for

QUESTIONS = [
    "Read this GST invoice and fill in the requested fields.",
    "Extract the invoice details according to the schema.",
    "Capture the parties, amounts and line items from this invoice.",
    "Pull the billing information from this tax invoice into the given JSON structure.",
    "What are the key details of this invoice? Return them using the schema.",
    "Fill in the schema using this tax invoice.",
    "Extract the requested invoice fields and computed figures.",
    "Read the invoice below and return the requested values as JSON.",
]
QUESTION_W = [9, 10, 7, 6, 3, 2, 2, 2]

BANKS = [("HDFC Bank", "HDFC"), ("ICICI Bank", "ICIC"), ("State Bank of India", "SBIN"), ("Axis Bank", "UTIB"),
         ("Kotak Mahindra Bank", "KKBK"), ("Canara Bank", "CNRB"), ("Punjab National Bank", "PUNB"),
         ("Bank of Baroda", "BARB"), ("Union Bank of India", "UBIN"), ("IDFC FIRST Bank", "IDFB"),
         ("Yes Bank", "YESB"), ("Federal Bank", "FDRL"), ("IndusInd Bank", "INDB")]
EXTRA_ITEMS = [
    ("Copper Armoured Cable 3.5C x 25 sqmm XLPE", "8544", "Mtr", (900, 1400), 18),
    ("Mono Laser Printer A4 Duplex 30ppm", "8443", "Nos", (12000, 21000), 18),
    ("ERP Implementation and Customization", "998313", "Job", (150000, 900000), 18),
    ("Sulphuric Acid 98% Commercial Grade", "2807", "Kg", (10, 18), 18),
    ("Road Freight FTL 32ft MXL Delhi to Mumbai (GTA)", "996511", "Job", (40000, 90000), 5),
    ("Knitted Elastic Tape 25mm", "5806", "Mtr", (6, 14), 12),
    ("Empty Hard Gelatin Capsules Size 0 (Box of 1000)", "9602", "Box", (220, 380), 18),
    ("3-Ply Corrugated Box 12x10x8 inch", "4819", "Nos", (12, 25), 12),
    ("Veg Buffet Catering per Plate", "996334", "Nos", (450, 900), 5),
    ("VAPT Security Audit - Web Application", "998319", "Job", (60000, 140000), 18),
    ("Kachi Ghani Mustard Oil", "1514", "Ltr", (150, 210), 5),
    ("NPK 19:19:19 Water Soluble Fertilizer", "3105", "Kg", (120, 200), 5),
    ("MR Grade Commercial Plywood 12mm", "4412", "Sqft", (40, 70), 18),
    ("NABL Calibration of Pressure Gauge", "998346", "Nos", (700, 1300), 18),
    ("Seamless Pipe ASTM A106 Gr B 2 inch Sch 40", "7304", "Mtr", (900, 1400), 18),
    ("Visiting Card Printing 350 GSM Matt Lamination (Box of 100)", "4911", "Box", (300, 450), 12),
    ("UPVC Sliding Window with 5mm Clear Glass", "3925", "Sqft", (450, 700), 18),
    ("UI/UX Design Services with Figma Prototypes", "998391", "Hrs", (1500, 3000), 18),
    ("SS 316 Bright Round Bar 25mm dia", "7222", "Kg", (380, 560), 18),
    ("Amoxicillin Capsules IP 500mg (10x10)", "3004", "Box", (450, 800), 12),
    ("Warehousing Storage Charges per Month", "996729", "Sqft", (25, 45), 18),
    ("Brown Envelope 10x12 inch 100 GSM", "4817", "Nos", (4, 9), 12),
    ("Black Galaxy Granite Slab 18mm Polished", "6802", "Sqft", (160, 280), 18),
    ("Mortise Lock with Handle Set 250mm", "8301", "Set", (1800, 3200), 18),
    ("CNC Turning Job Work Charges", "998898", "Hrs", (800, 1400), 12),
    ("Red Chilli Powder Teja", "0904", "Kg", (200, 340), 5),
    ("Back Office Data Entry Services", "998599", "Hrs", (300, 520), 18),
    ("Poly Aluminium Chloride 30% Powder", "2827", "Kg", (38, 60), 18),
    ("Spray Dried Instant Coffee", "2101", "Kg", (900, 1500), 18),
    ("Manufactured Sand (M-Sand) Zone II", "2505", "MT", (900, 1500), 5),
    ("Round Neck T-Shirt 180 GSM with Logo Print", "6109", "Nos", (250, 450), 5),
    ("Part Load Road Transportation Charges", "996511", "Kg", (3, 7), 12),
    ("Annual Software Licence - Antivirus Endpoint", "998434", "Nos", (900, 2200), 18),
    ("Hydraulic Hose Assembly 1/2 inch 2 Wire", "4009", "Nos", (450, 1200), 18),
    ("Office Chair Ergonomic Mesh High Back", "9401", "Nos", (5500, 11000), 18),
    ("Tata Salt Iodised 1kg (Bag of 25)", "2501", "Bag", (450, 650), 0),
]
ALL_ITEMS = ITEMS + EXTRA_ITEMS
BULK_UOM = {"Kg", "Ltr", "Mtr", "Sqft", "MT", "Qtl"}
FRACTIONAL_UOM = {"Kg", "Ltr", "MT", "Qtl", "Mtr", "Sqft"}

SELLER_ALIASES = ["seller", "supplier", "vendor"]
BUYER_ALIASES = ["buyer", "customer", "bill_to"]
SHIP_ALIASES = ["ship_to", "consignee", "delivery_address"]
BANK_ALIASES = ["bank_details", "remittance_account"]
SELLER_DESC = "The business issuing the invoice."
BUYER_DESC = "The party being billed (Bill To)."
SHIP_DESC = ("The separate shipping/consignee party, only if the document shows one. "
             "Use null if the document has no separate ship-to/consignee block.")
BANK_DESC = "Seller bank account for payment. Use null if no bank details are printed."


# --------------------------------------------------------------------------- words
_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two(n):
    return _ONES[n] if n < 20 else (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else ""))


def _three(n):
    h, r = divmod(n, 100)
    out = []
    if h:
        out.append(_ONES[h] + " Hundred")
    if r:
        out.append(_two(r))
    return " ".join(out)


def words_indian(n: int) -> str:
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thou, n = divmod(n, 1000)
    if crore:
        parts.append(words_indian(crore) + " Crore")
    if lakh:
        parts.append(_two(lakh) + " Lakh")
    if thou:
        parts.append(_two(thou) + " Thousand")
    if n:
        parts.append(_three(n))
    return " ".join(parts)


def amount_words(x: float) -> str:
    rupees = int(round(x * 100)) // 100
    paise = int(round(x * 100)) % 100
    s = "Rupees " + words_indian(rupees)
    if paise:
        s += f" and {paise} Paise"
    return s + " Only"


# --------------------------------------------------------------------------- data model
@dataclass
class Line:
    desc: str
    hsn: str
    uom: str
    qty: float
    rate: float
    disc: float
    gross: float
    taxable: float
    gst: int
    tax: float


@dataclass
class Party:
    name: str
    street: str
    city: str
    state: str
    code: str
    pin: str
    gstin: str
    phone: str | None
    email: str | None


def _email(name: str, rng) -> str:
    w = name.split()[0].lower().replace("'", "")
    return f"{rng.choice(['accounts', 'billing', 'sales', 'finance', 'info'])}@{w}{rng.choice(['.com', '.co.in', '.in'])}"


def _party(rng, city_tuple=None, *, phone_p=0.8, email_p=0.6) -> Party:
    c = city_tuple or rng.choice(CITIES)
    name = company(rng)
    return Party(
        name=name,
        street=f"{rng.randint(1, 999)}, {rng.choice(STREETS + [person(rng).split()[1] + ' ' + rng.choice(['Street', 'Path', 'Road', 'Marg', 'Chowk', 'Zila', 'Circle', 'Nagar'])])}",
        city=c[0], state=c[1], code=c[2], pin=f"{rng.randint(110000, 855999)}", gstin=gstin(rng, c[2]),
        phone=phone(rng) if rng.random() < phone_p else None,
        email=_email(name, rng) if rng.random() < email_p else None,
    )


def _inv_number(rng) -> str:
    return rng.choice([
        lambda: f"SI-26-{rng.randint(1000, 9999)}",
        lambda: f"INV/2026-27/{rng.randint(1, 9999):04d}",
        lambda: f"GST-{rng.randint(1, 9999):04d}",
        lambda: f"TI/{rng.randint(100, 999)}/26-27",
        lambda: f"{rng.choice(['MH', 'KA', 'TN', 'DL', 'GJ'])}{rng.randint(2600000, 2699999)}",
        lambda: f"INV-{rng.randint(10000, 99999)}",
    ])()


def _qty(rng, uom, rate):
    if rate > 100000:
        return rng.randint(1, 12)
    if rate > 20000:
        return rng.randint(1, 25)
    if uom in BULK_UOM:
        q = rng.randint(2, 420)
        if uom in FRACTIONAL_UOM and rng.random() < 0.2:
            q = q + 0.5
        return q
    if uom in ("Job", "Month", "Year", "Trip", "Night"):
        return rng.randint(1, 20)
    if uom == "Hrs":
        return rng.choice([4, 5, 8, 10, 12, 16, 20, 24, 40, 60, 80, 100, 120])
    return rng.randint(1, 60)


def _lines(rng, n, with_disc) -> list[Line]:
    for _ in range(50):
        picks = rng.sample(ALL_ITEMS, min(n, len(ALL_ITEMS)))
        out = []
        for desc, hsn, uom, (lo, hi), typ in picks:
            rate = round(rng.uniform(lo, hi), 2)
            qty = _qty(rng, uom, rate)
            gst = typ if rng.random() < 0.65 else rng.choice([0, 5, 5, 12, 18, 18, 28])
            disc = rng.choice([0, 0, 0, 2.5, 5, 7.5, 10, 12, 15]) if with_disc else 0
            gross = round(qty * rate, 2)
            taxable = round(gross * (1 - disc / 100), 2)
            tax = round(taxable * gst / 100, 2)
            out.append(Line(desc, hsn, uom, qty, rate, disc, gross, taxable, gst, tax))
        vals = [l.taxable for l in out]
        if len(set(vals)) == len(vals) and min(vals) > 0:
            return out
    return out


def _qty_s(q):
    return str(int(q)) if q == int(q) else f"{q:g}"


# --------------------------------------------------------------------------- invoice
def _make_invoice(rng):
    seller = _party(rng, phone_p=0.9, email_p=0.7)
    inter = rng.random() < 0.5
    if inter:
        bc = rng.choice([c for c in CITIES if c[1] != seller.state])
    else:
        bc = rng.choice([c for c in CITIES if c[1] == seller.state])
    buyer = _party(rng, bc, phone_p=0.6, email_p=0.5)
    consignee = None
    if rng.random() < 0.35:
        consignee = _party(rng, phone_p=0.5, email_p=0.3)
    pos_party = consignee or buyer
    pos_state, pos_code = pos_party.state, pos_party.code
    gst_type = "CGST_SGST" if pos_state == seller.state else "IGST"

    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 360))
    tr = rng.random()
    if tr < 0.72:
        n_days = rng.choice([7, 10, 15, 15, 30, 30, 30, 45, 45, 60, 90])
        terms = rng.choice([f"Net {n_days}", f"Net {n_days}", f"Net {n_days}", f"{n_days} days from invoice date",
                            f"Within {n_days} days"])
        due = date + dt.timedelta(days=n_days)
    elif tr < 0.82:
        terms, due = "Due on receipt", None
    elif tr < 0.9:
        terms, due = rng.choice(["50% advance, balance on delivery", "100% advance", "Against delivery"]), None
    elif tr < 0.95:
        n_days = rng.choice([15, 30, 45])
        terms, due = None, date + dt.timedelta(days=n_days)
    else:
        terms, due = None, None

    n = rng.choices(range(3, 26), weights=[6, 7, 8, 8, 7, 7, 6, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2])[0]
    with_disc = rng.random() < 0.3
    lines = _lines(rng, n, with_disc)
    taxable_total = round(sum(l.taxable for l in lines), 2)
    tax_total = round(sum(l.tax for l in lines), 2)
    cgst = round(sum(round(l.tax / 2, 2) for l in lines), 2)  # per-line halves, as printed in split tables
    sgst = round(tax_total - cgst, 2)
    pre = round(taxable_total + tax_total, 2)
    if rng.random() < 0.65:
        grand = float(round(pre))
        round_off = round(grand - pre, 2)
    else:
        grand, round_off = pre, None
    if round_off == 0:
        round_off = None

    inv = dict(
        seller=seller, buyer=buyer, consignee=consignee, pos_state=pos_state, pos_code=pos_code, gst_type=gst_type,
        number=_inv_number(rng), date=date, due=due, terms=terms, lines=lines, with_disc=with_disc,
        taxable_total=taxable_total, tax_total=tax_total, cgst=cgst, sgst=sgst, grand=grand, round_off=round_off,
        po=(rng.choice([f"PO-{rng.randint(10000, 99999)}", f"PO/2026/{rng.randint(1000, 9999)}",
                        f"45{rng.randint(10000000, 99999999)}"]) if rng.random() < 0.5 else None),
        so=(f"SO/{rng.randint(1000, 9999)}" if rng.random() < 0.6 else None),
        eway=(f"{rng.randint(100000000000, 999999999999)}" if rng.random() < 0.3 else None),
        supersedes=None, bank=None, paid=None,
    )
    if rng.random() < 0.15:
        inv["supersedes"] = _inv_number(rng)
        while inv["supersedes"] == inv["number"]:
            inv["supersedes"] = _inv_number(rng)
    if rng.random() < 0.5:
        bname, bcode = rng.choice(BANKS)
        inv["bank"] = dict(name=bname, acct=str(rng.randint(10 ** 10, 10 ** 14 - 1)), ifsc=ifsc(rng, bcode),
                           branch=seller.city)
    return inv


# --------------------------------------------------------------------------- renderers
def _d(rng, d, fmt):
    return fmt_date(d, rng, fmt) if d else ""


def _addr_lines(p: Party, style: str):
    if style == "classic":
        return [p.street + ", " + p.city, f"{p.state} - {p.pin}"]
    if style == "ledger":
        return [f"Address: {p.street}, {p.city} - {p.pin}"]
    return [p.street, f"{p.city}, {p.state} {p.pin}"]


def render_classic(inv, rng):
    s, b, c = inv["seller"], inv["buyer"], inv["consignee"]
    F = "%d/%m/%Y"
    L = ["REVISED TAX INVOICE" if inv["supersedes"] else "TAX INVOICE", s.name, "Invoice No.", inv["number"]]
    a = _addr_lines(s, "classic")
    L += [a[0], "Dated", _d(rng, inv["date"], F), a[1]]
    if inv["supersedes"]:
        L += ["Original Invoice No.", inv["supersedes"]]
    if inv["so"]:
        L += ["Sales Order Ref.", inv["so"]]
    if inv["po"]:
        L += ["Buyer's Order No.", inv["po"]]
    L += [f"GSTIN/UIN: {s.gstin}"]
    if inv["due"]:
        L += ["Due Date", _d(rng, inv["due"], F)]
    if inv["eway"]:
        L += ["e-Way Bill No.", inv["eway"]]
    L += [f"State Name: {s.state}, Code: {s.code}"]
    if inv["terms"]:
        L += (["Mode/Terms of Payment", inv["terms"]] if rng.random() < 0.6 else [f"Mode/Terms of Payment {inv['terms']}"])
    if s.phone:
        L.append(f"Ph: {s.phone}")
    if s.email:
        L.append(f"E-Mail: {s.email}")
    L += ["Buyer (Bill to)"]
    pos = [f"Place of Supply: {inv['pos_state']} ({inv['pos_code']})"]
    blk = [b.name] + _addr_lines(b, "classic") + [f"GSTIN/UIN: {b.gstin}", f"State Name: {b.state}, Code: {b.code}"]
    if b.phone:
        blk.append(f"Contact: {b.phone}")
    if b.email:
        blk.append(f"E-Mail: {b.email}")
    L += (pos + blk) if rng.random() < 0.5 else (blk[:1] + pos + blk[1:])
    if c:
        L += ["Consignee (Ship to)", c.name] + _addr_lines(c, "classic") + [f"GSTIN/UIN: {c.gstin}",
                                                                           f"State Name: {c.state}, Code: {c.code}"]
        if c.phone:
            L.append(f"Contact: {c.phone}")
        if c.email:
            L.append(f"E-Mail: {c.email}")
    hdr = "HSN/SAC Qty Unit Rate " + ("Disc % " if inv["with_disc"] else "") + "Taxable Value GST % Tax Amt"
    L += ["SI", "Description of Goods/Services", hdr] if rng.random() < 0.6 else ["SI", "Description of Goods/Services " + hdr]
    for i, l in enumerate(inv["lines"], 1):
        nums = f"{l.hsn} {_qty_s(l.qty)} {l.uom} {inr(l.rate)} " + (f"{l.disc:g} " if inv["with_disc"] else "") + \
               f"{inr(l.taxable)} {l.gst}% {inr(l.tax)}"
        r = rng.random()
        if r < 0.55:
            L += [f"{i} {l.desc}", nums]
        elif r < 0.85:
            L += [f"{i} {l.desc} {nums}"]
        elif r < 0.93 and i == 1:
            L += [nums, f"{i} {l.desc}"]
        else:
            L += [str(i), l.desc, nums]
    L += ["Taxable Value", inr(inv["taxable_total"])]
    if inv["gst_type"] == "IGST":
        L += ["IGST", inr(inv["tax_total"])]
    else:
        L += ["CGST", inr(inv["cgst"]), "SGST", inr(inv["sgst"])]
    if inv["round_off"] is not None:
        L += ["Round Off", f"{inv['round_off']:.2f}"]
    L += ["Total", f"₹ {inr(inv['grand'])}", f"Amount Chargeable (in words): {amount_words(inv['grand'])}"]
    if rng.random() < 0.7:
        L += ["HSN/SAC", "Taxable Value", "Rate", "Tax Amount"]
        for l in inv["lines"]:
            L += [l.hsn, f"{inr(l.taxable)} {l.gst}%", inr(l.tax)]
    if inv["bank"]:
        bk = inv["bank"]
        L += ["Company's Bank Details", f"Bank Name: {bk['name']}", f"A/c No .: {bk['acct']}",
              f"Branch & IFS Code: {bk['branch']} & {bk['ifsc']}"]
    L += [f"for {s.name}", "Authorised Signatory", "This is a Computer Generated Invoice"]
    return "\n".join(L)


def render_ledger(inv, rng):
    s, b, c = inv["seller"], inv["buyer"], inv["consignee"]
    F = rng.choice(["%d/%m/%Y", "%d-%m-%Y"])
    lines = inv["lines"]
    per_page = rng.choice([10, 12, 14]) if len(lines) > 12 else 99
    pages = [lines[i:i + per_page] for i in range(0, len(lines), per_page)]
    npg = len(pages)
    contact = f"GSTIN: {s.gstin}" + (f" Tel: {s.phone}" if s.phone else "") + (f" {s.email}" if s.email else "")

    def header(pg):
        return [s.name, "REVISED TAX INVOICE" if inv["supersedes"] else "TAX INVOICE",
                f"{s.street}, {s.city}, {s.state} - {s.pin}", f"Invoice No: {inv['number']}", contact,
                f"Invoice Date: {_d(rng, inv['date'], F)}", f"Page {pg} of {npg}"]

    L = header(1)
    L += ["Details of Receiver (Billed to)"] + (["Details of Consignee (Shipped to)"] if c else []) + ["Other references"]
    L += [f"Name: {b.name}"] + ([f"Name: {c.name}"] if c else [])
    L += [f"Address: {b.street}, {b.city} - {b.pin}"]
    if c:
        L += [f"Place of Supply: {inv['pos_state']} ({inv['pos_code']})", f"Address: {c.street}, {c.city} - {c.pin}"]
    refs = []
    if inv["so"]:
        refs.append(f"Sales Order: {inv['so']}")
    if inv["po"]:
        refs.append(f"PO No: {inv['po']}")
    L += refs[:1]
    L += [f"State: {b.state} State Code: {b.code}"] + ([f"State: {c.state} State Code: {c.code}"] if c else [])
    if not c:
        L += [f"Place of Supply: {inv['pos_state']} ({inv['pos_code']})"]
    L += [f"GSTIN: {b.gstin}"] + ([f"GSTIN: {c.gstin}"] if c else [])
    L += refs[1:]
    if inv["due"]:
        L.append(f"Payment Due: {_d(rng, inv['due'], F)}")
    if inv["eway"]:
        L.append(f"E-Way Bill: {inv['eway']}")
    if inv["supersedes"]:
        L.append(f"Supersedes Invoice: {inv['supersedes']}")
    if b.phone:
        L.append(f"Phone: {b.phone}")
    if b.email and rng.random() < 0.7:
        L.append(f"Email: {b.email}")
    hdr_a = ["HSN/SAC Qty UOM", "Rate Taxable GST", "S.No", "Description", "(INR) Value Rate", "GST Amt"]
    hdr_b = ["S.No", "Description", "HSN/SAC Qty UOM Rate (INR) " + ("Disc% " if inv["with_disc"] else "") +
             "Taxable Value GST Rate GST Amt"]
    run = 0.0
    k = 0
    for pi, pg in enumerate(pages, 1):
        if pi > 1:
            L += [""] + header(pi)
            L += hdr_b + ["Brought forward from previous page", inr(run)]
        else:
            L += hdr_b if (inv["with_disc"] or rng.random() < 0.5) else hdr_a
        for l in pg:
            k += 1
            nums = f"{l.hsn} {_qty_s(l.qty)} {l.uom} {inr(l.rate)} " + (f"{l.disc:g} " if inv["with_disc"] else "") + \
                   f"{inr(l.taxable)} {l.gst}% {inr(l.tax)}"
            r = rng.random()
            if r < 0.6:
                L += [f"{k} {l.desc}", nums]
            elif r < 0.9 or len(l.desc) < 40:
                L += [f"{k} {l.desc} {nums}"]
            else:
                cut = l.desc.rfind(" ", 0, len(l.desc) - 8)
                L += [str(k), l.desc[:cut], l.desc[cut + 1:], nums]
            run = round(run + l.taxable, 2)
        if pi < npg:
            L += ["Carried forward to next page", inr(run)]
    L += ["Total Taxable Value", inr(inv["taxable_total"])]
    if inv["gst_type"] == "IGST":
        L += ["Add: IGST", inr(inv["tax_total"])]
    else:
        L += ["Add: CGST", inr(inv["cgst"]), "Add: SGST/UTGST", inr(inv["sgst"])]
    if inv["round_off"] is not None:
        L += ["Round Off", f"{inv['round_off']:.2f}"]
    L += ["Invoice Total (INR)", inr(inv["grand"]), f"Total Invoice Value (in words): {amount_words(inv['grand'])}"]
    if inv["terms"]:
        L.append(f"Terms of payment: {inv['terms']}")
    if inv["bank"]:
        bk = inv["bank"]
        L.append(f"Bank: {bk['name']} | A/c: {bk['acct']} | IFSC: {bk['ifsc']}")
    L += [f"For {s.name}", "Authorised Signatory"]
    return "\n".join(L)


def render_modern(inv, rng):
    s, b, c = inv["seller"], inv["buyer"], inv["consignee"]
    F = "%d %b %Y"
    L = [s.name]
    if rng.random() < 0.5:
        L += ["Invoice", s.street, f"{s.city}, {s.state} {s.pin}"]
    else:
        L += [s.street, "Invoice", f"{s.city}, {s.state} {s.pin}"]
    L += [f"GSTIN {s.gstin}", f"# {inv['number']}"]
    if inv["supersedes"]:
        L.append(f"Revised invoice - replaces {inv['supersedes']}")
    L.append(" | ".join(x for x in [s.email, s.phone] if x))
    L += ["BILLED TO"] + (["DELIVER TO"] if c else []) + ["ISSUE DATE"]
    L += [b.name] + ([c.name] if c else []) + [_d(rng, inv["date"], F)]
    L += [b.street] + ([c.street] if c else [])
    L += [f"{b.city}, {b.state} {b.pin}"]
    if inv["due"]:
        L += ["DUE DATE"]
    if b.email:
        L.append(b.email)
    L += [f"GSTIN {b.gstin}"]
    if c:
        L += [f"{c.city}, {c.state} {c.pin}", f"GSTIN {c.gstin}"]
    if inv["due"]:
        L.append(_d(rng, inv["due"], F))
    L += ["PLACE OF SUPPLY"]
    if inv["po"]:
        L += ["YOUR PO"]
    L += [f"{inv['pos_state']} ({inv['pos_code']})"]
    if inv["po"]:
        L += [inv["po"]]
    if inv["so"]:
        L += ["OUR ORDER REF", inv["so"]]
    if inv["eway"]:
        L += ["E-WAY BILL", inv["eway"]]
    L += ["Item", "HSN/SAC Qty Unit price " + ("Disc " if inv["with_disc"] else "") + "GST Amount"]
    for l in inv["lines"]:
        tail = f"{_qty_s(l.qty)} {l.uom} {intl(l.rate)} " + (f"{l.disc:g}% " if inv["with_disc"] else "") + \
               f"{l.gst}% {intl(l.taxable)}"
        if rng.random() < 0.5:
            L += [l.desc, l.hsn, tail]
        else:
            L += [l.desc, f"{l.hsn} {tail}"]
    L += ["Subtotal (taxable)", f"Rs. {intl(inv['taxable_total'])}"]
    if inv["gst_type"] == "IGST":
        L += ["Integrated GST", f"Rs. {intl(inv['tax_total'])}"]
    else:
        L += ["Central GST", f"Rs. {intl(inv['cgst'])}", "State GST", f"Rs. {intl(inv['sgst'])}"]
    if inv["round_off"] is not None:
        L += ["Rounding", f"{inv['round_off']:.2f}"]
    L += ["Total", f"Rs. {intl(inv['grand'])}"]
    if inv["paid"] is not None:
        L += ["Paid", f"Rs. {intl(inv['paid'])}", "Amount due", f"Rs. {intl(round(inv['grand'] - inv['paid'], 2))}"]
    L += [amount_words(inv["grand"]).replace(" Only", " Only")]
    if inv["terms"]:
        L += ["PAYMENT TERMS"]
    if inv["bank"]:
        L += ["PAY BY BANK TRANSFER"]
    if inv["terms"]:
        L += [inv["terms"]]
    if inv["bank"]:
        bk = inv["bank"]
        L += [bk["name"], f"Account {bk['acct']}", f"IFSC {bk['ifsc']}"]
    L += [f"Thank you for your business. Goods once sold will not be taken back. Subject to {s.city} jurisdiction."]
    return "\n".join(L)


def render_split_tax(inv, rng):
    """NEW layout: pipe table with per-line CGST/SGST (or IGST) split."""
    s, b, c = inv["seller"], inv["buyer"], inv["consignee"]
    F = "%d-%b-%Y"
    igst = inv["gst_type"] == "IGST"
    L = [f"{s.name.upper()}", f"{s.street}, {s.city} - {s.pin}, {s.state}",
         f"GSTIN: {s.gstin}" + (f" | Ph: {s.phone}" if s.phone else "") + (f" | {s.email}" if s.email else ""),
         "-" * 60, ("REVISED " if inv["supersedes"] else "") + "TAX INVOICE (ORIGINAL FOR RECIPIENT)", "-" * 60]
    kv = [("Invoice No", inv["number"]), ("Invoice Date", _d(rng, inv["date"], F))]
    if inv["supersedes"]:
        kv.append(("Against Invoice", inv["supersedes"]))
    if inv["due"]:
        kv.append(("Due Date", _d(rng, inv["due"], F)))
    if inv["po"]:
        kv.append(("Buyer PO", inv["po"]))
    if inv["so"]:
        kv.append(("Our Ref", inv["so"]))
    if inv["eway"]:
        kv.append(("EWB No", inv["eway"]))
    kv.append(("Place of Supply", f"{inv['pos_code']}-{inv['pos_state']}"))
    kv.append(("Reverse Charge", "No"))
    for k, v in kv:
        L.append(f"{k:<16}: {v}")
    L += ["", "Bill To:", b.name, f"{b.street}, {b.city}", f"{b.state} ({b.code}) - {b.pin}", f"GSTIN: {b.gstin}"]
    if b.phone:
        L.append(f"Mobile: {b.phone}")
    if b.email:
        L.append(f"Email: {b.email}")
    if c:
        L += ["", "Ship To:", c.name, f"{c.street}, {c.city}", f"{c.state} ({c.code}) - {c.pin}", f"GSTIN: {c.gstin}"]
        if c.phone:
            L.append(f"Mobile: {c.phone}")
        if c.email:
            L.append(f"Email: {c.email}")
    cols = "# | Particulars | HSN | Qty | Rate | " + ("Disc% | " if inv["with_disc"] else "") + "Taxable | " + \
           ("IGST% | IGST" if igst else "CGST% | CGST | SGST% | SGST") + " | Line Total"
    L += ["", cols]
    for i, l in enumerate(inv["lines"], 1):
        if igst:
            t = f"{l.gst}% | {inr(l.tax)}"
        else:
            hc = round(l.tax / 2, 2)
            hs = round(l.tax - hc, 2)
            t = f"{l.gst / 2:g}% | {inr(hc)} | {l.gst / 2:g}% | {inr(hs)}"
        row = f"{i} | {l.desc} | {l.hsn} | {_qty_s(l.qty)} {l.uom} | {inr(l.rate)} | " + \
              (f"{l.disc:g} | " if inv["with_disc"] else "") + f"{inr(l.taxable)} | {t} | {inr(round(l.taxable + l.tax, 2))}"
        L.append(row)
    L += ["", f"Total Taxable Amount : {inr(inv['taxable_total'])}"]
    if igst:
        L.append(f"Total IGST : {inr(inv['tax_total'])}")
    else:
        L += [f"Total CGST : {inr(inv['cgst'])}", f"Total SGST : {inr(inv['sgst'])}"]
    if inv["round_off"] is not None:
        L.append(f"Round Off : {inv['round_off']:+.2f}")
    L += [f"Grand Total : {inr(inv['grand'])}", f"In Words: {amount_words(inv['grand'])}"]
    if inv["terms"]:
        L.append(f"Payment Terms: {inv['terms']}")
    if inv["bank"]:
        bk = inv["bank"]
        L += ["Bank Details:", f"{bk['name']}, {bk['branch']} Branch", f"A/C No: {bk['acct']}", f"IFSC: {bk['ifsc']}"]
    L += ["E. & O.E.", f"For {s.name}", "(Authorised Signatory)"]
    return "\n".join(L)


def render_itemised_kv(inv, rng):
    """NEW layout: each line item as a multi-line block; summary key/values at the end."""
    s, b, c = inv["seller"], inv["buyer"], inv["consignee"]
    F = "%b %d, %Y"
    L = ["GST INVOICE", s.name, f"{s.street}", f"{s.city} {s.pin}, {s.state} (State Code {s.code})",
         f"GST No.: {s.gstin}"]
    if s.phone:
        L.append(f"Contact: {s.phone}")
    if s.email:
        L.append(f"Mail: {s.email}")
    L += [f"Bill No. {inv['number']}", f"Bill Date {_d(rng, inv['date'], F)}"]
    if inv["due"]:
        L.append(f"Pay By {_d(rng, inv['due'], F)}")
    if inv["supersedes"]:
        L.append(f"This invoice cancels and replaces invoice {inv['supersedes']}")
    L += ["Customer:", b.name, f"{b.street}, {b.city} {b.pin}", f"{b.state}", f"GST No.: {b.gstin}"]
    if b.phone:
        L.append(f"Tel {b.phone}")
    if b.email:
        L.append(f"Mail: {b.email}")
    if c:
        L += ["Deliver At (Consignee):", c.name, f"{c.street}, {c.city} {c.pin}", f"{c.state}", f"GST No.: {c.gstin}"]
        if c.phone:
            L.append(f"Tel {c.phone}")
        if c.email:
            L.append(f"Mail: {c.email}")
    L.append(f"Supply State: {inv['pos_state']} / {inv['pos_code']}")
    if inv["po"]:
        L.append(f"Customer PO Ref: {inv['po']}")
    if inv["so"]:
        L.append(f"Internal Order: {inv['so']}")
    if inv["eway"]:
        L.append(f"E-way Bill: {inv['eway']}")
    L.append("ITEMS")
    for i, l in enumerate(inv["lines"], 1):
        L.append(f"{i}) {l.desc}")
        d = f" | Disc {l.disc:g}%" if inv["with_disc"] else ""
        L.append(f"   HSN {l.hsn} | {_qty_s(l.qty)} {l.uom} @ {inr(l.rate)}{d} | Value {inr(l.taxable)} | GST {l.gst}% = {inr(l.tax)}")
    L += ["SUMMARY", f"Value of Supply  {inr(inv['taxable_total'])}"]
    if inv["gst_type"] == "IGST":
        L.append(f"IGST  {inr(inv['tax_total'])}")
    else:
        L += [f"CGST  {inr(inv['cgst'])}", f"SGST  {inr(inv['sgst'])}"]
    if inv["round_off"] is not None:
        L.append(f"Rounded Off  {inv['round_off']:.2f}")
    L += [f"Net Payable  ₹{inr(inv['grand'])}", amount_words(inv["grand"])]
    if inv["terms"]:
        L.append(f"Terms: {inv['terms']}")
    if inv["bank"]:
        bk = inv["bank"]
        L.append(f"Remit to {bk['name']} A/c {bk['acct']} IFSC {bk['ifsc']}")
    L.append("Thank you!")
    return "\n".join(L)


RENDERERS = {"classic_gst": render_classic, "ledger_long": render_ledger, "modern": render_modern,
             "split_tax": render_split_tax, "itemised_kv": render_itemised_kv}
LAYOUT_W = {"classic_gst": 3, "ledger_long": 3, "modern": 3, "split_tax": 2, "itemised_kv": 2}


# --------------------------------------------------------------------------- fields
def _party_fields(p: Party | None, alias: str, gstin_desc: str, w: float) -> list[Field]:
    v = (lambda attr: getattr(p, attr) if p else None)
    return [
        Field(["company_name", "name"], "Name exactly as printed.", "string", v("name"), alias, w),
        Field(["gstin_uin", "gstin"], gstin_desc, "string", v("gstin"), alias, w),
        Field(["pin_code", "postal_code", "pincode"], "Six-digit PIN code as a string.", "string", v("pin"), alias, w),
        Field(["state"], "State name only, without any state code.", "string", v("state"), alias, w),
        Field(["city"], "City name only.", "string", v("city"), alias, w),
        Field(["email", "email_address"], "Email address.", "string", v("email"), alias, w),
        Field(["contact_number", "phone"], "Phone number exactly as printed.", "string", v("phone"), alias, w),
    ]


def _fields(inv, rng, layout):
    L = inv["lines"]
    top_rate = max(l.gst for l in L)
    largest = max(L, key=lambda l: l.taxable)
    smallest = min(L, key=lambda l: l.taxable)
    A = "analysis"
    fs = [
        Field(["invoice_number", "invoice_no", "bill_number"],
              "The number of this invoice exactly as printed (not a PO, order or earlier invoice number).", "string",
              inv["number"], None, 1.3),
        Field(["invoice_date", "bill_date", "date_of_issue"], "Invoice date in", "date", inv["date"], None, 1.2),
        Field(["due_date", "payment_due_date"], "Payment due date in", "date", inv["due"], None, 1.2),
        Field(["place_of_supply", "supply_state"], "Place of supply as a state name only, without the state code.",
              "string", inv["pos_state"], None, 1.3),
        Field(["payment_terms", "terms_of_payment"], "Payment terms exactly as printed.", "string", inv["terms"], None, 1.2),
        Field(["gst_type", "tax_type"], "Which GST applies: IGST for inter-state supply, CGST_SGST for intra-state supply.",
              "string", inv["gst_type"], None, 1.0),
        Field(["e_way_bill_number", "eway_bill_no"], "E-way bill number.", "string", inv["eway"], None, 1.2),
        Field(["po_number", "purchase_order_number"], "Buyer's purchase order number exactly as printed.", "string",
              inv["po"], None, 1.0),
        Field(["original_invoice_number", "replaces_invoice", "supersedes_invoice_number"],
              "If this is a revised invoice, the number of the earlier invoice it replaces.", "string",
              inv["supersedes"], None, 1.0),
        # analysis (computed)
        Field(["line_count", "number_of_lines"], "Number of billed line items.", "integer", len(L), A, 2.5),
        Field(["total_discount_given", "discount_total"],
              "Total discount given across all lines (quantity x rate minus taxable value); 0 if none.", "number",
              round(sum(l.gross - l.taxable for l in L), 2), A, 4.0),
        Field(["total_tax", "gst_total"], "Total GST across all lines (CGST + SGST, or IGST), before any round-off.",
              "number", inv["tax_total"], A, 2.5),
        Field(["smallest_line_taxable_value", "lowest_line_value"], "Taxable value of the smallest line.", "number",
              smallest.taxable, A, 2.5),
        Field(["low_rate_taxable_total", "taxable_at_5_or_less"],
              "Sum of the taxable values of lines with a GST rate of 5% or less; 0 if none.", "number",
              round(sum(l.taxable for l in L if l.gst <= 5), 2), A, 4.0),
        Field(["tax_on_18_percent_lines", "gst_18_total"], "Total GST on lines taxed at 18%; 0 if none.", "number",
              round(sum(l.tax for l in L if l.gst == 18), 2), A, 4.0),
        Field(["days_until_due", "credit_days"], "Days from the invoice date to the due date.", "integer",
              (inv["due"] - inv["date"]).days if inv["due"] else None, A, 2.5),
        Field(["low_rate_line_count", "lines_taxed_5_or_less"], "Number of lines with a GST rate of 5% or less.",
              "integer", sum(1 for l in L if l.gst <= 5), A, 4.0),
        Field(["taxable_at_top_rate", "highest_rate_taxable_value"],
              "Sum of the taxable values of the lines with the highest GST rate on the invoice.", "number",
              round(sum(l.taxable for l in L if l.gst == top_rate), 2), A, 4.0),
        Field(["lines_10k_or_more", "count_large_lines"], "Number of lines with a taxable value of 10,000 or more.",
              "integer", sum(1 for l in L if l.taxable >= 10000), A, 4.0),
        Field(["largest_line_description", "biggest_item"],
              "Description, exactly as printed, of the line with the largest taxable value.", "string", largest.desc, A, 2.5),
    ]
    # amounts
    AM = "amount_summary"
    fs += [
        Field(["sgst", "sgst_total"], "Total SGST amount.", "number",
              inv["sgst"] if inv["gst_type"] == "CGST_SGST" else None, AM, 0.4),
        Field(["cgst", "cgst_total"], "Total CGST amount.", "number",
              inv["cgst"] if inv["gst_type"] == "CGST_SGST" else None, AM, 0.3),
        Field(["igst", "igst_total"], "Total IGST amount.", "number",
              inv["tax_total"] if inv["gst_type"] == "IGST" else None, AM, 0.3),
        Field(["grand_total", "invoice_total"], "Final invoice total including tax.", "number", inv["grand"], AM, 0.5),
        Field(["taxable_value_total", "total_taxable_value"], "Total taxable value before tax.", "number",
              inv["taxable_total"], AM, 0.3),
    ]
    if inv["paid"] is not None:
        fs.append(Field(["amount_due", "balance_due"], "Balance still payable.", "number",
                        round(inv["grand"] - inv["paid"], 2), AM, 1.5))
    # parties
    sa, ba = rng.choice(SELLER_ALIASES), rng.choice(BUYER_ALIASES)
    fs += _party_fields(inv["seller"], sa, "Seller's 15-character GSTIN.", 0.25)
    fs += _party_fields(inv["buyer"], ba, "Buyer's 15-character GSTIN.", 0.25)
    if rng.random() < 0.4:
        fs += _party_fields(inv["consignee"], "ship_to", "Consignee's 15-character GSTIN.", 0.2)
    if rng.random() < 0.4:
        bk = inv["bank"] or {}
        fs += [Field(["account_number"], "Account number as a string of digits.", "string", bk.get("acct"), "bank_details", 0.3),
               Field(["ifsc", "ifsc_code"], "11-character IFSC code.", "string", bk.get("ifsc"), "bank_details", 0.3),
               Field(["bank_name"], "Bank name.", "string", bk.get("name"), "bank_details", 0.2)]
    return fs, sa, ba


# --------------------------------------------------------------------------- schema post-processing
def _cname(s, camel_style):
    if not camel_style:
        return s
    p = s.split("_")
    return p[0] + "".join(x[:1].upper() + x[1:] for x in p[1:])


_GROUP_FIX = {}
for _a in SELLER_ALIASES:
    _GROUP_FIX[_a] = SELLER_DESC
for _a in BUYER_ALIASES:
    _GROUP_FIX[_a] = BUYER_DESC
for _a in ["analysis", "computed_figures"]:
    _GROUP_FIX[_a] = "Figures worked out from the line items."
_GROUP_FIX["amount_summary"] = "Invoice-level amounts."
_GROUP_FIX["ship_to"] = "The consignee (Ship To) party."
_GROUP_FIX["bank_details"] = "Seller bank account for payment."


def _fix_props(props):
    for key, v in props.items():
        if "properties" in v:
            snake = "".join("_" + ch.lower() if ch.isupper() else ch for ch in key)
            if snake in _GROUP_FIX:
                v["description"] = _GROUP_FIX[snake]
            _fix_props(v["properties"])
        else:
            d = v.get("description", "")
            d = d.replace("in ISO 8601 (YYYY-MM-DD)", "in ISO 8601 format (YYYY-MM-DD)")
            v["description"] = d
            if d.startswith("Which GST applies"):
                v["enum"] = ["IGST", "CGST_SGST", None]


def _nullable_block(inv, rng, camel_style, kind):
    """Optional ["object","null"] block (ship-to or bank) as seen in practice data."""
    if kind == "ship":
        p = inv["consignee"]
        opts = [("name", "Name exactly as printed.", "name"), ("company_name", "Name exactly as printed.", "name"),
                ("contact_number", "Phone number exactly as printed.", "phone"),
                ("email", "Email address.", "email"),
                ("gstin", "Consignee's 15-character GSTIN.", "gstin"), ("city", "City name only.", "city"),
                ("pin_code", "Six-digit PIN code as a string.", "pin"),
                ("postal_code", "Six-digit PIN code as a string.", "pin")]
        key, desc = rng.choice(SHIP_ALIASES), SHIP_DESC
        get = (lambda a: getattr(p, a)) if p else None
    else:
        bk = inv["bank"]
        opts = [("account_number", "Account number as a string of digits.", "acct"),
                ("ifsc", "11-character IFSC code.", "ifsc"), ("ifsc_code", "11-character IFSC code.", "ifsc"),
                ("bank_name", "Bank name.", "name")]
        key, desc = rng.choice(BANK_ALIASES), BANK_DESC
        get = (lambda a: bk[a]) if bk else None
    chosen, seen = [], set()
    for name, d, attr in rng.sample(opts, len(opts)):
        if attr in seen:
            continue
        seen.add(attr)
        chosen.append((name, d, attr))
        if len(chosen) >= rng.randint(2, 4):
            break
    props, val = {}, {}
    for name, d, attr in chosen:
        k = _cname(name, camel_style)
        props[k] = {"type": ["string", "null"], "description": d + " Use null if the document does not state it."}
        val[k] = get(attr) if get else None
    sch = {"type": ["object", "null"], "description": desc, "properties": props, "required": list(props),
           "additionalProperties": False}
    return _cname(key, camel_style), sch, (val if get else None)


_AMBIGUOUS_PLAIN = {"company_name", "name", "gstin_uin", "gstin", "pin_code", "postal_code", "pincode", "state", "city",
                    "email", "email_address", "contact_number", "phone"}


def _snake(k):
    return "".join("_" + ch.lower() if ch.isupper() else ch for ch in k)


# --------------------------------------------------------------------------- v2: array fields
_LI_DESC = (["description", "item_description", "item"], "Description exactly as printed.", "string")


def _item_specs(inv, layout):
    """(key, spec, getter) for each per-line attribute that is printed in this layout."""
    specs = [
        ("hsn", (["hsn_sac", "hsn_code", "hsn"], "HSN/SAC code as a string.", "string"), lambda l: l.hsn),
        ("qty", (["quantity", "qty"], "Quantity billed.", "number"), lambda l: l.qty),
        ("uom", (["unit", "uom"], "Unit of measure exactly as printed.", "string"), lambda l: l.uom),
        ("rate", (["unit_price", "rate"], "Rate per unit, before any discount.", "number"), lambda l: l.rate),
        ("taxable", (["taxable_value", "amount"], "Taxable value of the line (after any discount, before tax).",
                     "number"), lambda l: l.taxable),
        ("gst", (["gst_rate", "tax_rate"], "GST rate in percent (e.g. 18 for 18%).", "number"), lambda l: l.gst),
    ]
    if inv["with_disc"]:
        specs.append(("disc", (["discount_percent", "disc_percent"], "Discount percentage on the line; 0 if none.",
                               "number"), lambda l: l.disc))
    if layout != "modern":  # modern prints no per-line tax amount
        specs.append(("tax", (["tax_amount", "gst_amount"], "GST amount on the line.", "number"), lambda l: l.tax))
    return specs


def _arr(names, desc, lines, chosen, weight=1.0):
    items = [_LI_DESC] + [spec for _, spec, _ in chosen]
    value = []
    for l in lines:
        o = {"description": l.desc}
        for _, spec, get in chosen:
            o[spec[0][0]] = get(l)
        value.append(o)
    return Field(names, desc, "array", value, None, weight, items=items)


def _array_fields(inv, rng, layout):
    L = inv["lines"]
    specs = _item_specs(inv, layout)
    k_max = 3 if len(L) > 18 else 5
    k = rng.randint(2, min(k_max, len(specs)))
    chosen = sorted(rng.sample(specs, k), key=lambda x: [s[0] for s in specs].index(x[0]))
    by = {s[0]: s for s in specs}
    cands = [(3.0, _arr(["line_items", "items", "invoice_lines", "billed_items"],
                        "Every billed line item on the invoice.", L, chosen))]
    pick = lambda *ks: [by[x] for x in ks if x in by]
    cands.append((1.2, _arr(["lines_taxed_at_18_percent", "gst_18_lines"],
                            "The line items taxed at 18% GST.", [l for l in L if l.gst == 18], pick("taxable", "tax"))))
    cands.append((1.2, _arr(["low_rate_lines", "lines_at_5_percent_or_less"],
                            "The line items with a GST rate of 5% or less.", [l for l in L if l.gst <= 5],
                            pick("gst", "taxable"))))
    cands.append((1.0, _arr(["large_lines", "lines_of_10k_or_more"],
                            "The line items with a taxable value of 10,000 or more.",
                            [l for l in L if l.taxable >= 10000], pick("qty", "taxable"))))
    if inv["with_disc"]:
        cands.append((0.8, _arr(["discounted_lines", "lines_with_discount"], "The line items that carry a discount.",
                                [l for l in L if l.disc > 0], pick("disc", "taxable"))))
    w = [c[0] for c in cands]
    return rng.choices([c[1] for c in cands], weights=w)[0]


def _flat_invoice_record(inv, rng, layout, text):
    """Flat schema: invoice header, vendor object and line_items."""
    camel_style = rng.random() < 0.3
    cn = camel if camel_style else (lambda x: x)
    s = inv["seller"]
    leaf = lambda kind, desc, val: _schema_for(Field(["x"], desc, kind, val), "x")
    props, gt = {}, {}

    def put(key, kind, desc, val):
        sch, v = leaf(kind, desc, val)
        props[cn(key)] = sch
        gt[cn(key)] = v

    put("invoice_number", "string",
        "The number of this invoice exactly as printed (not a PO, order or earlier invoice number).", inv["number"])
    put("issue_date", "date", "Invoice date in", inv["date"])
    vp, vg = {}, {}
    for key, desc, val in (("name", "Seller's name exactly as printed.", s.name), ("city", "Seller's city name only.", s.city)):
        sch, v = leaf("string", desc, val)
        vp[key], vg[key] = sch, v
    props["vendor"] = {"type": "object", "description": SELLER_DESC, "properties": vp, "required": list(vp),
                       "additionalProperties": False}
    gt["vendor"] = vg
    put("currency", "string", "ISO 4217 code of the invoice currency.", "INR")
    put("subtotal", "number", "Total taxable value before tax.", inv["taxable_total"])
    put("tax", "number", "Total GST (CGST + SGST, or IGST), before any round-off.", inv["tax_total"])
    put("total", "number", "Final invoice total including tax.", inv["grand"])
    specs = {x[0]: x for x in _item_specs(inv, layout)}
    chosen = [("qty", (["quantity"], "Quantity billed.", "number"), specs["qty"][2]),
              ("rate", (["unit_price"], "Rate per unit, before any discount.", "number"), specs["rate"][2]),
              ("taxable", (["amount"], "Line amount before tax (taxable value).", "number"), specs["taxable"][2])]
    f = _arr(["line_items"], "Every billed line item on the invoice.", inv["lines"], chosen)
    f.items = [(["description"], _LI_DESC[1], "string")] + f.items[1:]
    sch, val = _array_schema(f, rng, cn)
    props[cn("line_items")], gt[cn("line_items")] = sch, val
    schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    _fix_props(schema["properties"])
    return {"context": text, "question": rng.choices(QUESTIONS, weights=QUESTION_W)[0],
            "json_schema": json.dumps(schema), "ground_truth": json.dumps(gt, ensure_ascii=False),
            "source_category": "invoice", "layout": layout, "schema_complexity": "hard"}


# --------------------------------------------------------------------------- main
def generate(rng: random.Random) -> dict:
    layout = rng.choices(list(LAYOUT_W), weights=list(LAYOUT_W.values()))[0]
    inv = _make_invoice(rng)
    if layout == "modern" and rng.random() < 0.35:
        inv["paid"] = round(inv["grand"] * rng.choice([0.25, 0.3, 0.4, 0.5]), 2)
    text = RENDERERS[layout](inv, rng)
    if layout in ("classic_gst", "ledger_long", "modern"):
        text = ocr_noise(text, rng, p=0.02)
    if rng.random() < 0.10:
        return _flat_invoice_record(inv, rng, layout, text)
    fields, sa, ba = _fields(inv, rng, layout)
    must = []
    if rng.random() < 0.45 / 0.9:  # ~45% of all records carry one array field
        af = _array_fields(inv, rng, layout)
        fields.append(af)
        must.append(af.names[0])
    if inv["paid"] is not None and rng.random() < 0.6:
        must.append("amount_due")
    question = rng.choices(QUESTIONS, weights=QUESTION_W)[0]
    for _ in range(30):  # reject draws where a party/ship-to group came out un-prefixed (ambiguous names)
        rec = build_record(fields, rng, context=text, question=question,
                           source_category="invoice", layout=layout, n_min=6, n_max=13, must=must)
        keys = {_snake(k) for k in json.loads(rec["json_schema"])["properties"]}
        if not keys & _AMBIGUOUS_PLAIN:
            break
    schema = json.loads(rec["json_schema"])
    gt = json.loads(rec["ground_truth"])
    camel_style = any(any(ch.isupper() for ch in k) for k in schema["properties"])
    # optional nullable object blocks (ship-to / bank), inserted at a random position
    for kind, p in (("ship", 0.25), ("bank", 0.2)):
        if rng.random() < p:
            key, sch, val = _nullable_block(inv, rng, camel_style, kind)
            if key in schema["properties"]:
                continue
            items = list(schema["properties"].items())
            pos = rng.randint(0, len(items))
            items.insert(pos, (key, sch))
            schema["properties"] = dict(items)
            gitems = list(gt.items())
            gitems.insert(pos, (key, val))
            gt = dict(gitems)
    schema["required"] = list(schema["properties"])
    _fix_props(schema["properties"])
    rec["json_schema"] = json.dumps(schema)
    rec["ground_truth"] = json.dumps(gt, ensure_ascii=False)
    return rec


if __name__ == "__main__":
    import sys
    r = generate(random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
    print(r["layout"], r["question"])
    print(r["context"])
    print(json.dumps(json.loads(r["json_schema"]), indent=1)[:3000])
    print(r["ground_truth"])
