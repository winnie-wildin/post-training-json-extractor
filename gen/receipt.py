"""Synthetic retail / restaurant receipts (OCR-text style) with computed ground truth.

Targets two failure modes seen on real receipts: copying the date in the requested format (not always ISO),
and telling the bill total apart from subtotal, tax, rounding, cash tendered and change. Regions and layouts
vary currency style, tax lines, label wording and how OCR splits labels from values.
"""
from __future__ import annotations

import datetime as dt
import random

from .common import CITIES, STREETS, Field, build_record, num, ocr_noise, rand_date

QUESTIONS = [
    "Extract the receipt details according to the schema.",
    "Read this receipt and fill in the requested fields.",
    "Pull the shop details, items and totals from this receipt.",
    "Fill in the schema using this till receipt.",
    "What are the key figures on this receipt? Return them using the schema.",
    "Extract the purchased items and the totals from this receipt.",
    "Extract the receipt header and total.",
]

REGIONS = {
    "in": dict(cur="INR", sym=["Rs.", "Rs", "₹", "INR", ""], dec=2, sep=",", dsep=".",
               dates=["%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d/%m/%y", "%d.%m.%Y", "%d %b %Y"],
               legal=["Pvt Ltd", "Private Limited", "LLP", "Enterprises"], taxid=["GSTIN", "GST No", "GSTIN/UIN"],
               pay=["cash", "cash", "card", "upi"], price=(20, 900), step=5),
    "my": dict(cur="MYR", sym=["RM", "RM ", ""], dec=2, sep=",", dsep=".",
               dates=["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d %b %Y", "%Y-%m-%d", "%d-%m-%y"],
               legal=["SDN BHD", "SDN. BHD.", "ENTERPRISE", "TRADING", "BHD"], taxid=["GST REG NO", "GST ID", "SST NO"],
               pay=["cash", "cash", "card", "e-wallet"], price=(1.5, 45), step=0.1),
    "id": dict(cur="IDR", sym=["Rp", "Rp.", "", ""], dec=0, sep=".", dsep=",",
               dates=["%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d.%m.%y", "%d/%m/%y"],
               legal=["PT", "CV"], taxid=["NPWP"], pay=["cash", "cash", "card", "e-wallet"],
               price=(5000, 85000), step=500),
    "us": dict(cur="USD", sym=["$", "$", "USD "], dec=2, sep=",", dsep=".",
               dates=["%m/%d/%Y", "%m/%d/%y", "%b %d, %Y", "%Y-%m-%d"],
               legal=["Inc", "LLC", "Co"], taxid=["Tax ID"], pay=["cash", "card", "card"], price=(1, 15), step=0.01),
}
BRANDS = ["Fresh Mart", "Daily Needs", "Kedai Runcit Maju", "Warung Sederhana", "Kopi Kita", "Sunrise Bakery",
          "Green Basket", "QuickStop", "Corner Cafe", "Spice Garden", "Toko Makmur", "Restoran Selera",
          "Medi Plus Pharmacy", "Book Nook", "Hardware Hub", "Chai Point", "Udupi Grand", "Burger Barn",
          "Noodle House", "Mama's Kitchen", "Sweet Tooth", "Pet World", "Stationery Corner", "Fuel Express"]
LEGAL_STEM = ["Maju Jaya", "Sri Lakshmi", "Golden Harvest", "Sinar Abadi", "Sentosa", "Everfresh", "Kirana",
              "Pacific Retail", "Berkat", "Harmony Foods", "Prima Rasa", "Lucky Star", "Anand", "Mega Mitra"]
ITEMS = {
    "in": ["Masala Dosa", "Filter Coffee", "Paneer Tikka", "Veg Biryani", "Butter Naan", "Amul Milk 1L",
           "Tata Salt 1kg", "Parle-G 250g", "Basmati Rice 5kg", "Sunflower Oil 1L", "Maggi 4-pack", "Lassi",
           "Dal Makhani", "Gulab Jamun (2 pcs)", "Paracetamol 650", "A4 Notebook", "Ball Pen Blue", "Samosa"],
    "my": ["Nasi Lemak", "Teh Tarik", "Roti Canai", "Mee Goreng", "Kopi O", "Milo Ais", "Ayam Goreng",
           "Gardenia Bread", "Dutch Lady Milk 1L", "Maggi Kari 5s", "Mineral Water 1.5L", "Char Kuey Teow",
           "Screw 8mm (pkt)", "PVC Tape", "Paint Brush 2in", "Panadol 10s", "Exercise Book", "Kaya Toast"],
    "id": ["Nasi Goreng", "Es Teh Manis", "Ayam Bakar", "Mie Ayam", "Kopi Susu", "Bakso Urat", "Es Jeruk",
           "Indomie Goreng", "Aqua 600ml", "Roti Bakar", "Sate Ayam", "Soto Betawi", "Teh Botol", "Pisang Goreng",
           "Gado Gado", "Jus Alpukat", "Kerupuk", "Nasi Putih"],
    "us": ["Coffee Lg", "Bagel w/ Cream Cheese", "Bananas 2lb", "Whole Milk Gal", "Paper Towels 6pk", "Eggs Dozen",
           "Chicken Sandwich", "Fries Med", "Iced Tea", "Shampoo 12oz", "Batteries AA 4pk", "Greek Yogurt",
           "Orange Juice 52oz", "Granola Bar", "Toothpaste", "Soda 2L", "Apples 3lb", "Muffin"],
}
TOTAL_LABELS = ["TOTAL", "Total", "GRAND TOTAL", "Grand Total", "AMOUNT DUE", "Net Payable", "NET TOTAL",
                "Total Amount", "TOTAL (INCL TAX)", "Bill Amount", "Total Due"]
STREETS_BY = {"my": ["Jalan Ampang", "Jalan SS 2/24", "Jalan Bukit Bintang", "Jalan Tun Razak", "Jalan Kuching", "Persiaran Gurney"],
              "id": ["Jl. Sudirman", "Jl. Gatot Subroto", "Jl. Thamrin", "Jl. Asia Afrika", "Jl. Pemuda", "Jl. Kemang Raya"],
              "us": ["Main St", "Oak Ave", "Elm St", "Congress Ave", "Market St", "5th Ave"]}
PHONE = {"in": lambda r: f"+91 {r.randint(70000, 99999)} {r.randint(10000, 99999)}" if r.random() < 0.6 else f"080-{r.randint(20000000, 29999999)}",
         "my": lambda r: f"03-{r.randint(1000, 9999)} {r.randint(1000, 9999)}",
         "id": lambda r: f"(021) {r.randint(1000000, 9999999)}",
         "us": lambda r: f"({r.randint(201, 989)}) {r.randint(200, 999)}-{r.randint(1000, 9999)}"}
CASH_LABELS = ["CASH", "Cash", "CASH TENDERED", "Tendered", "Cash Received", "PAID", "Amount Tendered", "TUNAI"]
CHANGE_LABELS = ["CHANGE", "Change", "CHANGE DUE", "Balance", "Change Returned", "KEMBALI"]


def _money(x, R, sym, rng):
    s = f"{abs(x):,.{R['dec']}f}"
    if R["sep"] != ",":
        s = s.replace(",", "§").replace(".", R["dsep"]).replace("§", R["sep"])
    s = ("-" if x < 0 else "") + s
    return (sym + s) if (sym and rng.random() < 0.35) else s


def _pad(left, right, W):
    return left + " " * max(2, W - len(left) - len(right)) + right


def _round(x, R):
    return round(x) if R["dec"] == 0 else round(x + 1e-9, 2)


def _tender(total, R, rng):
    if rng.random() < 0.12:
        return total
    if R["cur"] == "IDR":
        steps = [10000, 20000, 50000, 100000]
    elif R["cur"] == "INR":
        steps = [10, 50, 100, 500]
    else:
        steps = [1, 5, 10, 20, 50]
    st = rng.choice([s for s in steps if s <= max(total, steps[0])] or steps[:1])
    v = (int(total // st) + 1) * st
    if v - total > 4 * st:
        v = (int(total // steps[0]) + 1) * steps[0]
    return _round(v, R)


def _make(rng):
    rk = rng.choices(list(REGIONS), weights=[3, 3, 2, 2])[0]
    R = REGIONS[rk]
    n = rng.choices([1, 2, 3, 4, 5, 6, 8, 10], weights=[1, 3, 4, 4, 3, 2, 1, 1])[0]
    names = rng.sample(ITEMS[rk], n)
    lo, hi = R["price"]
    items = []
    for nm in names:
        q = rng.choices([1, 2, 3, 4, 6], weights=[10, 4, 2, 1, 0.5])[0]
        u = round(rng.uniform(lo, hi) / R["step"]) * R["step"]
        u = _round(max(u, R["step"]), R)
        items.append({"name": nm, "quantity": q, "unit_price": u, "amount": _round(q * u, R)})
    sub = _round(sum(i["amount"] for i in items), R)
    disc = 0
    if rng.random() < 0.18:
        disc = _round(sub * rng.choice([0.05, 0.1, 0.15]), R) if rng.random() < 0.6 else _round(rng.choice([1, 2, 5]) * (1000 if rk == "id" else (10 if rk == "in" else 1)), R)
        disc = min(disc, _round(sub * 0.3, R))
    svc_rate = rng.choice([0.05, 0.1]) if (rk in ("id", "my") and rng.random() < 0.35) else 0
    svc = _round((sub - disc) * svc_rate, R)
    tax_rate = {"in": rng.choice([0.05, 0.12, 0.18]), "my": rng.choice([0.06, 0.08]), "id": rng.choice([0.1, 0.11]),
                "us": rng.choice([0.0625, 0.0725, 0.0825, 0.08875])}[rk]
    has_tax = rng.random() < 0.85
    inclusive = has_tax and rk in ("my", "in") and rng.random() < 0.3
    base = sub - disc + svc
    if not has_tax:
        tax = 0
    elif inclusive:
        tax = _round(base - base / (1 + tax_rate), R)
    else:
        tax = _round(base * tax_rate, R)
    pre = _round(base + (0 if inclusive else tax), R)
    rnd = 0
    if rk == "my" and rng.random() < 0.6:
        rnd = _round(round(pre * 20) / 20 - pre, R)
    elif rk == "in" and rng.random() < 0.5:
        rnd = _round(round(pre) - pre, R)
    total = _round(pre + rnd, R)
    pay = rng.choice(R["pay"])
    cash = _tender(total, R, rng) if pay == "cash" else None
    change = _round(cash - total, R) if cash is not None else None
    city = rng.choice(CITIES)[0] if rk == "in" else rng.choice({
        "my": ["Kuala Lumpur", "Petaling Jaya", "Shah Alam", "Johor Bahru", "Penang"],
        "id": ["Jakarta Selatan", "Bandung", "Surabaya", "Tangerang", "Bekasi"],
        "us": ["Austin, TX", "Columbus, OH", "San Jose, CA", "Denver, CO", "Raleigh, NC"]}[rk])
    brand = rng.choice(BRANDS)
    legal = f"{rng.choice(LEGAL_STEM)} {rng.choice(R['legal'])}" if rng.random() < 0.6 else None
    if legal and legal.split()[-1] in ("PT", "CV"):
        legal = f"{legal.split()[-1]} {' '.join(legal.split()[:-1])}"
    if rk == "my" and legal and rng.random() < 0.5:
        legal = legal.upper()
    street = rng.choice(STREETS if rk == "in" else STREETS_BY[rk])
    addr = [f"{rng.randint(1, 250)} {street}" if rk == "us" else f"No. {rng.randint(1, 250)}, {street}",
            city + (f" {rng.randint(10000, 99999)}" if rk in ("my", "id", "us") else f" - {rng.randint(110001, 699999)}")]
    if rng.random() < 0.3:
        addr.insert(1, rng.choice(["Ground Floor", "Lot G-12", "Blok B", "Suite 4", "Shop 7, City Mall"]))
    when = dt.datetime.combine(rand_date(rng, dt.date(2024, 1, 1), dt.date(2026, 12, 31)),
                               dt.time(rng.randint(7, 22), rng.randint(0, 59), rng.randint(0, 59)))
    return dict(rk=rk, R=R, items=items, sub=sub, disc=disc, svc=svc, svc_rate=svc_rate, tax=tax, tax_rate=tax_rate,
                has_tax=has_tax, inclusive=inclusive, rnd=rnd, total=total, pay=pay, cash=cash, change=change,
                brand=brand, legal=legal, addr=addr, when=when, card4=f"{rng.randint(0, 9999):04d}" if pay == "card" else None,
                receipt_no=rng.choice(["", "INV", "R", "CS", "B"]) + str(rng.randint(10000, 9999999)),
                cashier=rng.choice(["ANITA", "Siti", "RAJ", "Budi", "Kevin", "MEI LING", "01", "Admin"]),
                phone=PHONE[rk](rng),
                taxid=(rng.choice(R["taxid"]), f"{rng.randint(10**11, 10**12 - 1)}") if rng.random() < 0.6 else None)


def _render(p, rng):
    R, rk = p["R"], p["rk"]
    W = rng.choice([32, 40, 42, 48])
    sym = rng.choice(R["sym"])
    M = lambda x: _money(x, R, sym, rng)
    split = rng.random() < 0.35  # OCR puts labels and values on separate lines (SROIE-like)
    L = []

    def kv(label, val):
        if split:
            L.extend([label, val])
        else:
            gap = max(1, W - len(label) - len(val))
            L.append(label + " " * gap + val)

    header = [p["brand"]] + ([p["legal"]] if p["legal"] else [])
    if p["legal"] and rng.random() < 0.3:
        header = [p["legal"]]  # some receipts print only the legal entity
    L += [h.center(W).rstrip() if not split else h for h in header]
    if p["legal"] and rk == "my" and rng.random() < 0.6:
        L.append(f"({rng.randint(100000, 999999)}-{rng.choice('ADKTUVWX')})")
    L += p["addr"]
    L.append(rng.choice(["Tel: ", "TEL ", "Ph: ", "Phone "]) + p["phone"])
    if p["taxid"]:
        L.append(f"{p['taxid'][0]}: {p['taxid'][1]}")
    if rk in ("my", "in") and rng.random() < 0.4:
        L.append(rng.choice(["TAX INVOICE", "SIMPLIFIED TAX INVOICE", "CASH BILL", "RECEIPT"]))
    L.append("-" * W)
    dfmt = rng.choice(R["dates"])
    d = p["when"].date()
    if dfmt == "%m/%d/%Y" and d.day <= 12:
        dfmt = "%b %d, %Y"  # keep US dates unambiguous
    dstr = d.strftime(dfmt)
    tstr = p["when"].strftime(rng.choice(["%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p"]))
    style = rng.randint(0, 4)
    rlabel = rng.choice(["Receipt No", "Bill No", "Invoice No", "Doc No", "No"] + (["No. Struk"] if rk == "id" else []))
    if style == 0:
        L += [f"Date: {dstr}  Time: {tstr}" if not split else f"Date: {dstr}", *([f"Time: {tstr}"] if split else []),
              f"{rlabel}: {p['receipt_no']}"]
    elif style == 1:
        L += [f"{rlabel}: {p['receipt_no']}", f"{dstr} {tstr}"]
    elif style == 2:
        L += [f"{dstr}  {tstr}  {rlabel} {p['receipt_no']}"[:W + 10]]
    elif style == 3:
        L += [f"DATE : {dstr}", f"TIME : {tstr}", f"{rlabel.upper()} : {p['receipt_no']}"]
    else:
        L += [f"{rlabel} {p['receipt_no']}", f"{('Tgl' if rk == 'id' else 'Date')} {dstr} {tstr}"]
    if rng.random() < 0.5:
        L.append(f"{rng.choice(['Cashier', 'Served by', 'Operator'] + (['Kasir'] if rk in ('id', 'my') else []))}: {p['cashier']}")
    L.append("-" * W)
    ilayout = rng.randint(0, 3)
    if ilayout == 0:
        L.append(f"{'Item':<{W - 16}}{'Qty':>4}{'Amount':>12}"[:W + 4])
    p["unit_shown"] = []
    for it in p["items"]:
        q, u, a = it["quantity"], M(it["unit_price"]), M(it["amount"])
        shown = (ilayout in (1, 3)) if not split else rng.random() < 0.7
        p["unit_shown"].append(shown)
        if split:
            L += [it["name"], f"{q} x {u}" if shown else str(q), a]
        elif ilayout == 0:
            L.append(f"{it['name'][:W - 17]:<{W - 16}}{q:>4}{a:>12}")
        elif ilayout == 1:
            L.append(it["name"])
            L.append(_pad(f"  {q} x {u}", a, W))
        elif ilayout == 2:
            L.append(_pad(f"{q} {it['name']}", a, W))  # CORD-like: qty first, line total last
        else:
            L.append(_pad(f"{it['name']} @{u} x{q}", a, W))
    L.append("-" * W)
    kv(rng.choice(["Subtotal", "SUB TOTAL", "Sub Total", "Total Sales (Excl. Tax)", "Gross"]), M(p["sub"]))
    if p["disc"]:
        kv(rng.choice(["Discount", "DISC", "Promo", "Member Discount"]), M(-p["disc"]))
    if p["svc"]:
        kv(f"{rng.choice(['Service', 'Service Charge', 'SVC'])} {int(p['svc_rate'] * 100)}%", M(p["svc"]))
    tax_lines = []
    if p["has_tax"]:
        pct = f"{p['tax_rate'] * 100:g}%"
        if rk == "in" and rng.random() < 0.6:
            half = _round(p["tax"] / 2, R)
            tax_lines = [(f"CGST {p['tax_rate'] * 50:g}%", half), (f"SGST {p['tax_rate'] * 50:g}%", _round(p["tax"] - half, R))]
        else:
            name = {"in": "GST", "my": rng.choice(["SST", "GST", "SR"]), "id": rng.choice(["PB1", "PPN", "Tax"]),
                    "us": "Sales Tax"}[rk]
            tax_lines = [(f"{name} {pct}" + (" (incl.)" if p["inclusive"] else ""), p["tax"])]
        if not p["inclusive"]:
            for lab, v in tax_lines:
                kv(lab, M(v))
    if p["rnd"]:
        kv(rng.choice(["Rounding", "Rounding Adj", "Round Off", "ROUNDING ADJUSTMENT"]), M(p["rnd"]))
    tl = rng.choice(TOTAL_LABELS)
    kv(tl, M(p["total"]))
    if p["inclusive"]:
        for lab, v in tax_lines:
            kv(lab, M(v))
    if p["pay"] == "cash":
        local = rk == "id"
        kv(rng.choice([c for c in CASH_LABELS if local or c != "TUNAI"]), M(p["cash"]))
        kv(rng.choice([c for c in CHANGE_LABELS if local or c != "KEMBALI"]), M(p["change"]))
    elif p["pay"] == "card":
        kv(rng.choice(["VISA", "MASTERCARD", "DEBIT CARD", "Card"]) + f" ****{p['card4']}", M(p["total"]))
    else:
        kv(rng.choice({"in": ["UPI", "PhonePe UPI", "GPay"], "my": ["Touch n Go eWallet", "GrabPay", "Boost"],
                       "id": ["QRIS", "GoPay", "OVO"], "us": ["Apple Pay"]}[rk]), M(p["total"]))
    if rng.random() < 0.5:
        L.append(f"Total Qty: {sum(i['quantity'] for i in p['items'])}" if rng.random() < 0.5
                 else f"Items: {len(p['items'])}")
    L.append(rng.choice(["Thank you! Please come again.", "THANK YOU", "Goods sold are not returnable.",
                         "Have a nice day!", "*** CUSTOMER COPY ***"] + (["Terima kasih"] if rk in ("id", "my") else [])))
    text = "\n".join(L)
    upper = rng.random() < 0.25
    if upper:
        text = text.upper()
    text = ocr_noise(text, rng, rng.choice([0.0, 0.02, 0.04]))
    printed = dstr.upper() if upper else dstr
    return text, (printed if printed in text else None), tstr.upper() if upper else tstr, tl, sym


def generate(rng: random.Random) -> dict:
    p = _make(rng)
    text, printed, tstr, tl, sym = _render(p, rng)
    it = p["items"]
    amounts = [i["amount"] for i in it]
    top = max(it, key=lambda i: i["amount"])
    upper = text.isupper() if any(c.isalpha() for c in text) else False
    U = (lambda s: s.upper() if (upper and isinstance(s, str)) else s)
    tq = sum(i["quantity"] for i in it)
    addr_sp, addr_c = " ".join(p["addr"]), ", ".join(p["addr"])
    shown_name = p["legal"] if (p["legal"] and p["brand"] not in text and p["brand"].upper() not in text) else p["brand"]
    pay_word = p["pay"]
    total_desc = rng.choice(["Total amount of the bill.", "Total amount paid.", "Final amount payable (after tax, discount and rounding).",
                             "Bill total the customer has to pay (not the cash handed over).", "Grand total of the receipt."])
    F = [
        Field(["store_name", "merchant_name", "shop_name", "vendor_name"], "Name of the shop or business at the top of the receipt, exactly as printed.",
              "string", U(shown_name), weight=1.5),
        Field(["company_name", "legal_entity", "registered_name"], "Registered company name (the legal entity) printed on the receipt.",
              "string", U(p["legal"]), weight=0.8),
        Field(["store_address", "address", "merchant_address"], "Address of the shop exactly as printed, with its lines joined by single spaces.",
              "string", U(addr_sp), weight=0.6),
        Field(["store_address", "address", "merchant_address"], "Address of the shop, with its lines joined by a comma and a space.",
              "string", U(addr_c), weight=0.6),
        Field(["phone", "telephone", "store_phone"], "Shop phone number as printed.", "string", U(p["phone"]), weight=0.5),
        Field(["tax_id", "tax_registration_number"], "Tax registration number (number only, without the label).", "string",
              p["taxid"][1] if p["taxid"] else None, weight=0.5),
        Field(["receipt_number", "bill_number", "invoice_number"], "Receipt or bill number.", "string", U(p["receipt_no"]), weight=0.8),
        Field(["date", "receipt_date", "transaction_date", "purchase_date"], "Date of the purchase,", "date", p["when"].date(),
              weight=2.5, printed=printed),
        Field(["time", "transaction_time"], "Time printed on the receipt, exactly as printed.", "string", tstr, weight=0.6),
        Field(["subtotal", "sub_total"], "Subtotal before tax, service charge and rounding.", "number", p["sub"], group="totals", weight=1.5),
        Field(["discount", "discount_amount"], "Discount amount as a positive number.", "number", p["disc"] or None, group="totals", weight=0.7),
        Field(["service_charge", "service"], "Service charge amount.", "number", p["svc"] or None, group="totals", weight=0.8),
        Field(["tax", "tax_amount", "total_tax"], "Total tax charged (all tax lines added together).", "number",
              p["tax"] if p["has_tax"] else None, group="totals", weight=1.5),
        Field(["rounding", "rounding_adjustment"], "Rounding adjustment (negative if it reduces the total).", "number",
              p["rnd"] or None, group="totals", weight=0.6),
        Field(["total", "total_amount", "grand_total", "amount_due"], total_desc, "number", p["total"], group="totals", weight=3.5),
        Field(["cash_paid", "cash_tendered", "amount_tendered"], "Cash handed over by the customer.", "number", p["cash"], group="payment", weight=2.0),
        Field(["change", "change_given", "change_due"], "Change given back to the customer.", "number", p["change"], group="payment", weight=2.0),
        Field(["payment_method", "paid_by"], "How the bill was paid: one of cash, card, upi or e-wallet.", "string", pay_word, group="payment", weight=1.2),
        Field(["card_last_four", "card_last4"], "Last four digits of the card used.", "string", p["card4"], group="payment", weight=0.5),
        Field(["currency", "currency_code"], "Currency of the amounts as an ISO 4217 code (for example INR, MYR, IDR or USD).",
              "string", p["R"]["cur"], weight=0.6),
        # computed
        Field(["item_count", "number_of_items", "line_item_count"], "Number of distinct item lines.", "integer", len(it), group="analysis", weight=1.2),
        Field(["total_quantity", "units_bought"], "Total quantity of all items added together.", "integer", tq, group="analysis", weight=1.0),
        Field(["most_expensive_item", "largest_line_item"], "Name of the item line with the highest amount, as printed.", "string",
              U(top["name"]) if amounts.count(top["amount"]) == 1 else None, group="analysis",
              weight=1.0 if amounts.count(top["amount"]) == 1 else 0.0),
        Field(["amount_before_tax", "net_before_tax"], "Subtotal minus discount plus service charge, before tax.", "number",
              _round(p["sub"] - p["disc"] + p["svc"], p["R"]), group="analysis", weight=0.6 if not p["inclusive"] else 0.0),
    ]
    F = [f for f in F if f.weight > 0]
    # the two address variants are alternatives; keep one
    addr_fields = [f for f in F if f.names[0] == "store_address"]
    F.remove(rng.choice(addr_fields))
    must = []
    if rng.random() < 0.55:
        F.append(Field(["items", "line_items", "purchased_items"], "Every purchased item line, in the order printed.", "array",
                       [{"name": U(i["name"]), "quantity": i["quantity"], "unit_price": num(i["unit_price"]) if us else None,
                         "amount": num(i["amount"])} for i, us in zip(it, p["unit_shown"])],
                       items=[(["name", "description", "item_name"], "Item name exactly as printed.", "string"),
                              (["quantity", "qty"], "Quantity bought.", "number"),
                              (["unit_price", "price_each"], "Price of one unit, if printed; null otherwise.", "number"),
                              (["amount", "line_total", "price"], "Line total printed for the item.", "number")]))
        must.append("items")
    if rng.random() < 0.8:
        must.append("total")
    if p["pay"] == "cash" and rng.random() < 0.6:
        must.append(rng.choice(["cash_paid", "change"]))
    if rng.random() < 0.5:
        must.append("date")
    return build_record(F, rng, context=text, question=rng.choice(QUESTIONS), source_category="receipt",
                        layout=p["rk"], n_min=4, n_max=11, must=must)


if __name__ == "__main__":
    import sys
    r = generate(random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
    print(r["context"]); print(r["json_schema"][:900]); print(r["ground_truth"])
