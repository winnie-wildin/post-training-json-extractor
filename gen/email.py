"""Synthetic email order-thread generator (source_category="email", layout="order_thread").

The thread is simulated as a state machine over line items; every answer is
computed from that state, so ground truth is exact by construction.
"""
from __future__ import annotations

import datetime as dt
import json
import random

from gen.common import (CITIES, COMPANY_A, COMPANY_B, FIRST, ITEMS, LAST, Field, build_record, inr, intl, num)

QUESTIONS = [
    "Read the email exchange and fill in the final order information.",
    "Extract the order details from this email thread.",
    "What was finally agreed in this order thread? Use the schema.",
    "Go through this email thread and capture the final order position using the schema.",
    "Fill in the schema with the order details as they stand at the end of these emails.",
    "Summarise the final state of this purchase order thread in the given JSON structure.",
    "From the emails below, extract the agreed order terms and computed figures.",
    "Read this buyer-supplier correspondence and return the final order details.",
]

EXTRA_ITEMS = [
    ("Structured LAN Cabling Cat6 per Node incl. I/O Box", "Nos", (1800, 2800)),
    ("Interior Wall Painting Work 2 Coats incl. Putty", "Sqft", (12, 30)),
    ("1121 Basmati Rice Golden Sella", "Kg", (95, 140)),
    ("Fabric Dyeing Job Work Reactive Shades", "Kg", (60, 110)),
    ("Back Office Data Entry Services", "Hrs", (140, 260)),
    ("Tally Prime Silver Single User Perpetual License", "Nos", (18000, 24000)),
    ("HDPE Plastic Pallet 1200x1000mm", "Nos", (2400, 3400)),
    ("Paracetamol Tablets IP 500mg (10x10 Strips)", "Box", (200, 320)),
    ("Soil Testing Report NPK & Micronutrients", "Nos", (400, 700)),
    ("On-Grid Solar Inverter 5kW Single Phase", "Nos", (42000, 56000)),
    ("MCB 63A Triple Pole C-Curve", "Nos", (1500, 2300)),
    ("VAPT Security Audit - Web Application", "Job", (120000, 200000)),
    ("Compatible Toner Cartridge 88A", "Nos", (700, 1100)),
    ("PPC Cement IS 1489 50kg Bag", "Bag", (330, 420)),
    ("Copper Bonded Earthing Electrode 3m x 17.2mm", "Nos", (3500, 6500)),
    ("Passenger Lift AMC 8 Passenger", "Year", (40000, 90000)),
    ("Wildcard SSL Certificate 1 Year", "Nos", (12000, 30000)),
    ("ERP Implementation and Customisation", "Job", (250000, 900000)),
    ("Neem Coated Urea 45kg Bag", "Bag", (250, 300)),
    ("MCCB 250A 4 Pole 36kA Thermal Magnetic", "Nos", (14000, 26000)),
    ("Distribution Transformer 250kVA 11/0.433kV Oil Cooled", "Nos", (280000, 420000)),
    ("4MP IP Dome Camera with IR 30m", "Nos", (2800, 4800)),
    ("Search Engine Optimisation Monthly Retainer", "Month", (18000, 45000)),
    ("Copper Armoured Cable 3.5C x 25 sqmm XLPE", "Mtr", (650, 1100)),
    ("Refined Sunflower Oil 15L Tin", "Tin", (1700, 2300)),
    ("JCB 3DX Backhoe Loader Hire with Operator", "Day", (6500, 11000)),
    ("Ergonomic Mesh Office Chair High Back", "Nos", (5500, 12000)),
    ("Stainless Steel Kitchen Sink 24x18 inch", "Nos", (2200, 4200)),
    ("Fire Extinguisher ABC Type 6kg ISI", "Nos", (1800, 3200)),
    ("Hand Sanitizer 5L Can", "Can", (600, 1100)),
    ("PVC Conduit Pipe 25mm Medium Gauge", "Mtr", (28, 60)),
    ("Housekeeping Services Unskilled Staff", "Month", (14000, 21000)),
    ("Digital Marketing Campaign Management", "Month", (30000, 80000)),
    ("Corporate Gift Hamper Premium", "Nos", (1200, 3500)),
    ("Industrial Exhaust Fan 24 inch", "Nos", (4500, 8500)),
    ("Cold Rolled Steel Sheet 1.2mm", "MT", (62000, 78000)),
    ("Chartered Bus Hire 45 Seater", "Trip", (18000, 42000)),
    ("Dell 24 inch LED Monitor Full HD", "Nos", (9500, 14000)),
    ("Water Purifier RO+UV 10L Commercial", "Nos", (14000, 26000)),
    ("Bitumen VG-30 Grade", "MT", (42000, 52000)),
]


def _catalog():
    out = [(d, u, rng) for d, _h, u, rng, _g in ITEMS]
    out += EXTRA_ITEMS
    return out


CATALOG = _catalog()
SITES = [c[0] for c in CITIES] + ["Madurai", "Vadodara", "Nashik", "Raipur", "Ranchi", "Mangaluru", "Hubballi",
                                  "Tiruppur", "Kanpur", "Agra", "Jodhpur", "Udaipur", "Rajkot", "Belagavi"]
DOMAINS = [".in", ".co.in", ".com"]

# ----------------------------------------------------------------- formatting


class Style:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.date_kind = rng.choice(["long", "short", "slash", "slash_time", "rfc", "us", "dmy_time", "mon_time"])
        self.body_date = rng.choice(["%d %B %Y", "%d/%m/%Y", "%d %b %Y", "%b %d, %Y", "%d-%m-%Y", "%d.%m.%Y"])
        if self.date_kind in ("slash", "slash_time"):
            self.body_date = "%d/%m/%Y"
        self.price_kind = rng.choice(["rs", "rs", "rs", "inr", "rupee", "rs_nosp"])
        self.lakh = rng.random() < 0.3
        self.indian = rng.random() < 0.85
        self.formal = rng.random() < 0.45
        self.sep = rng.choice(["\n---\n", "\n---\n", "\n\n", "\n________________________________\n", "\n-----\n"])
        self.quote_replies = rng.random() < 0.35
        self.per = rng.choice(["per", "/", "per"])
        self.with_at = rng.random() < 0.6

    def hdr_date(self, d: dt.date, rng: random.Random, hm=None) -> str:
        h, m = hm if hm else (rng.randint(8, 19), rng.choice([0, 5, 10, 12, 15, 20, 22, 30, 35, 40, 45, 48, 50, 55]))
        k = self.date_kind
        if k == "long":
            return f"{d.day} {d.strftime('%B %Y')}"
        if k == "short":
            return f"{d.day:02d} {d.strftime('%b %Y')}"
        if k == "slash":
            return d.strftime("%d/%m/%Y")
        if k == "slash_time":
            return d.strftime("%d/%m/%Y") + f" {h:02d}:{m:02d}"
        if k == "rfc":
            return d.strftime("%a, ") + f"{d.day} " + d.strftime("%b %Y") + f" {h:02d}:{m:02d}" + rng.choice([" IST", ""])
        if k == "us":
            return d.strftime("%b %d, %Y") + f" {h:02d}:{m:02d}"
        if k == "dmy_time":
            return d.strftime("%d %b %Y") + f", {h:02d}:{m:02d}"
        return d.strftime("%b %d, %Y") + f", {h:02d}:{m:02d}"

    def bd(self, d: dt.date) -> str:
        s = d.strftime(self.body_date)
        if self.body_date == "%d %B %Y" and s.startswith("0"):
            s = s[1:]
        return s

    def money(self, x: float, allow_lakh=True) -> str:
        if allow_lakh and self.lakh and x >= 100000 and round(x / 100000, 2) * 100000 == round(x, 2):
            return f"Rs. {x / 100000:.2f} lakh".replace(".00 lakh", " lakh")
        body = inr(x) if self.indian else intl(x)
        return {"rs": f"Rs. {body}", "inr": f"INR {body}", "rupee": f"₹{body}", "rs_nosp": f"Rs.{body}"}[self.price_kind]


def _qty(q):
    return str(int(q)) if q == int(q) else f"{q:g}"


# ------------------------------------------------------------------- state


class Item:
    def __init__(self, desc, uom, qty, price):
        self.desc, self.uom = desc, uom
        self.orig_qty = qty
        self.qty = qty
        self.quoted = None
        self.price = price
        self.cancelled = False

    def changed(self):
        return (not self.cancelled) and (self.qty != self.orig_qty or self.price != self.quoted)


def _price(rng, lo, hi, lakh):
    if lakh and lo >= 100000 and rng.random() < 0.6:
        return round(rng.uniform(lo, hi) / 1000) * 1000.0  # clean lakh figure e.g. 1.63 lakh
    p = rng.uniform(lo, hi)
    return round(p, rng.choice([2, 2, 2, 0]))


def generate(rng: random.Random) -> dict:
    st = Style(rng)
    # parties
    b_first, b_last = rng.choice(FIRST), rng.choice(LAST)
    s_first, s_last = rng.choice(FIRST), rng.choice(LAST)
    while s_last == b_last:
        s_last = rng.choice(LAST)
    b_co_word, s_co_word = rng.choice(COMPANY_A), rng.choice(COMPANY_A)
    while s_co_word == b_co_word:
        s_co_word = rng.choice(COMPANY_A)
    b_co = f"{b_co_word} {rng.choice(COMPANY_B)} {rng.choice(['Pvt Ltd', 'Pvt Ltd', 'Ltd', 'Private Limited', 'LLP'])}"
    s_co = f"{s_co_word} {rng.choice(COMPANY_B)} {rng.choice(['Industries', 'Traders', 'Enterprises', 'Supplies', 'Pvt Ltd', 'Solutions'])}"
    dom_b = b_co_word.lower().replace(" ", "") + rng.choice(DOMAINS)
    dom_s = s_co_word.lower().replace(" ", "") + rng.choice(DOMAINS)
    b_mail = f"{b_first.lower()}.{b_last.lower().replace(chr(39), '')}@{dom_b}"
    s_mail = f"{s_first.lower()}.{s_last.lower().replace(chr(39), '')}@{dom_s}"
    b_phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}" if rng.random() < 0.6 else None
    s_phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}" if rng.random() < 0.4 else None
    city = rng.choice(SITES)

    # items
    n_items = rng.randint(2, 8)
    picks = rng.sample(CATALOG, n_items)
    items = []
    for desc, uom, (lo, hi) in picks:
        if hi > 100000:
            q = rng.choice([1, 1, 2, 3, 5])
        elif hi > 10000:
            q = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 20])
        else:
            q = rng.choice([2, 5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 120, 150, 200, 250, 500])
        items.append(Item(desc, uom, q, _price(rng, lo, hi, st.lakh)))
    for it in items:
        it.quoted = it.price
    # unique highest price
    prices = [it.price for it in items]
    if prices.count(max(prices)) > 1:
        items[prices.index(max(prices))].price += 1.0
        items[prices.index(max(prices))].quoted = items[prices.index(max(prices))].price

    quote_ref = f"QT-{rng.randint(1000, 9999)}"
    has_quote_ref = rng.random() < 0.88
    advance = rng.choice([None, None, None, 10, 15, 20, 25, 30, 50])
    terms = rng.choice(["Net 30", "Net 45", "Net 15", "Net 60", "Due on receipt", "30 days from invoice"])
    po_no = f"PO/{rng.choice(['2026', '2026', '25-26', '26-27'])}/{rng.randint(100, 9999)}"
    d0 = dt.date(2026, 1, 5) + dt.timedelta(days=rng.randint(0, 300))
    day = [d0]

    limit = [None]  # after the PO, events must stay before the delivery date

    def tick(lo=0, hi=3):
        nd = day[0] + dt.timedelta(days=rng.randint(lo, hi))
        if limit[0] is not None and nd > limit[0]:
            nd = max(day[0], limit[0])
        day[0] = nd
        return day[0]

    mails = []  # (from_is_buyer, date, subject, body)

    sal = {}
    for to_buyer, (first, last) in ((True, (b_first, b_last)), (False, (s_first, s_last))):
        if st.formal:
            sal[to_buyer] = [rng.choice([f"Dear {rng.choice(['Mr.', 'Ms.'])} {last},", f"Dear {first},", "Dear Sir/Madam,"])]
        else:
            sal[to_buyer] = [f"Dear {first} ji,", f"{first} ji,"] if rng.random() < 0.5 else [f"Dear {first},", f"Hi {first},", f"{first},"]

    def greet(to_buyer: bool):
        return rng.choice(sal[to_buyer])

    def sign(from_buyer: bool, full=True):
        first, last = (b_first, b_last) if from_buyer else (s_first, s_last)
        close = rng.choice(["Rgds,", "Regards,", "Best regards,", "Thanks & Rgds,", "Warm regards,"]) if not st.formal \
            else rng.choice(["Regards,", "Best regards,", "Warm regards,", "Thanks and regards,"])
        lines = [close]
        if full:
            lines.append(f"{first} {last}")
            lines.append(b_co if from_buyer else s_co)
            ph = b_phone if from_buyer else s_phone
            if ph and rng.random() < 0.85:
                lines.append(ph)
        else:
            lines.append(first)
        return "\n".join(lines)

    def line(i, it, with_price=True, with_qty=True):
        s = f"{i}. {it.desc}"
        if with_qty:
            s += f" - {_qty(it.qty)} {it.uom}"
        if with_price:
            if st.with_at and with_qty:
                s += f" @ {st.money(it.price)}" + (f" {st.per} {it.uom}" if rng.random() < 0.5 else "")
            else:
                s += f" - {st.money(it.price)} {st.per} {it.uom}" + (f" - qty {_qty(it.qty)}" if not with_qty else "")
        return s

    listing = []  # last numbered listing (for "item 3" references)

    def active():
        return [it for it in items if not it.cancelled]

    def numbered(its, **kw):
        listing[:] = its
        return "\n".join(line(i + 1, it, **kw) for i, it in enumerate(its))

    def ref(it):
        if it in listing and rng.random() < 0.3:
            return f"item {listing.index(it) + 1} ({it.desc})" if rng.random() < 0.6 else f"item no. {listing.index(it) + 1}"
        return it.desc

    # ---- 1. RFQ
    subj = rng.choice([f"RFQ - Misc items for {city} site", f"Request for Quotation - {city} delivery",
                       f"Enquiry for supply at {city}", f"Requirement - {city} project"])
    skip_rfq = rng.random() < 0.12
    if not skip_rfq:
        body = (f"{greet(False)}\n\n" +
                rng.choice([f"Pls send your best quote for below items, delivery {city}:",
                            f"Greetings from {b_co}.\n\nWe would like to request your best quotation for the following items, to be delivered to our facility in {city}:",
                            f"Need your rates for the below, delivery at {city}:"]) + "\n\n" +
                numbered(items, with_price=False) + "\n\n" +
                rng.choice(["Pls revert asap with unit rates and payment terms.", "Pls also mention payment terms. Need it asap.",
                            "Kindly include unit prices and your advance requirements.", "Pls quote at the earliest."]) +
                "\n\n" + sign(True))
        mails.append((True, tick(0, 0), subj, body))
    # ---- 2. Quote
    qline = f"PFA our quote no. {quote_ref}." if has_quote_ref else "Pls find our rates below."
    pay = f"Payment terms: {terms}." if advance is None else rng.choice(
        [f"Payment: {advance}% advance, balance {terms}.", f"We require an advance of {advance}% against the order. Balance {terms}."])
    body = (f"{greet(True)}\n\n" + rng.choice(["Thx for the enquiry. ", "Thank you for your enquiry. ", ""]) + qline +
            " " + rng.choice(["Unit rates as below:", "Summary below:", "Details:"]) + "\n\n" +
            numbered(items, with_price=True, with_qty=rng.random() < 0.7) + "\n\n" + pay +
            (f"\nDelivery: {city}." if rng.random() < 0.5 else "") + "\n\n" + sign(False))
    mails.append((False, tick(1, 3), ("RE: " + subj) + (f" - Quote {quote_ref}" if has_quote_ref else ""), body))
    qref_txt = quote_ref if has_quote_ref else "your quote"

    # ---- optional pre-PO renegotiation
    def renegotiate(pre_po: bool):
        cands = [it for it in active()]
        it = rng.choice(cands)
        old = it.price
        ask = round(old * rng.uniform(0.85, 0.95), 2)
        b1 = (f"{greet(False)}\n\n{ref(it)} - {st.money(old)} is on the higher side. " +
              rng.choice([f"Can you do {st.money(ask)}?", "Pls revise.", "Pls give your best rate."]) +
              (f" Also pls note qty for {it.desc} goes to {_qty(it.qty)} {it.uom}." if False else "") +
              "\n\n" + sign(True, full=rng.random() < 0.5))
        mails.append((True, tick(1, 3), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision", b1))
        outcome = rng.random()
        if outcome < 0.15:  # declined, no change
            b2 = (f"{greet(True)}\n\nSorry, {st.money(old)} is already our best rate for {it.desc}. "
                  f"We cannot revise further.\n\n" + sign(False, full=False))
            mails.append((False, tick(0, 2), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision", b2))
            b3 = f"{greet(False)}\n\nOk, noted. Rates as quoted then.\n\n" + sign(True, full=False)
            mails.append((True, tick(0, 2), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision", b3))
            return
        offer = round(old * rng.uniform(0.9, 0.99), 2)
        b2 = (f"{greet(True)}\n\nNoted. For {it.desc} we can do {st.money(offer, allow_lakh=False)} {st.per} {it.uom}, "
              f"qty {_qty(it.qty)} {it.uom} unchanged. All other rates as per {qref_txt}.\n\n" + sign(False, full=False))
        mails.append((False, tick(0, 2), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision", b2))
        final = offer
        if outcome > 0.7:  # buyer counters, settle in between
            counter = round((offer + ask) / 2, 2)
            mails.append((True, tick(0, 1), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision",
                          f"{greet(False)}\n\nCan you meet us at {st.money(counter, allow_lakh=False)} for {it.desc}? Will confirm immediately.\n\n" + sign(True, full=False)))
            final = round(rng.choice([counter, (counter + offer) / 2]), 2)
            mails.append((False, tick(0, 1), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision",
                          f"{greet(True)}\n\nFinal rate {st.money(final, allow_lakh=False)} {st.per} {it.uom} for {it.desc}. This is the best we can do.\n\n" + sign(False, full=False)))
        mails.append((True, tick(0, 1), f"RE: {'Quote ' + quote_ref if pre_po else po_no} - rate revision",
                      f"{greet(False)}\n\n{rng.choice(['Ok, agreed.', 'Accepted.', 'Fine, we accept.'])} {st.money(final, allow_lakh=False)} for {it.desc}.\n\n" + sign(True, full=False)))
        it.price = final

    if rng.random() < 0.3:
        renegotiate(True)

    # ---- delivery date
    deliv = None
    initial_deliv = None
    if rng.random() < 0.4:
        mails.append((True, tick(0, 2), f"RE: Quote {qref_txt} - delivery date",
                      f"{greet(False)}\n\nRates ok. Pls confirm earliest delivery date to {city}. Will release PO once confirmed.\n\n" + sign(True, full=False)))
        deliv = tick(0, 0) + dt.timedelta(days=rng.randint(28, 60))
        mails.append((False, tick(0, 2), f"RE: Quote {qref_txt} - delivery date",
                      f"{greet(True)}\n\nWe can deliver all items to {city} by {st.bd(deliv)}." +
                      (f" Payment {terms} as per quote." if rng.random() < 0.5 else "") + "\n\nPls send PO.\n\n" + sign(False, full=False)))

    # ---- PO
    po_date = tick(1, 4)
    order_date = po_date
    if deliv is None:
        deliv = po_date + dt.timedelta(days=rng.randint(20, 55))
    po_body = (f"{greet(False)}\n\n" + rng.choice([
        f"PFA PO no. {po_no} dated {st.bd(po_date)} against your quote {qref_txt}.",
        f"We are pleased to confirm our order against {qref_txt}. Please treat this email as our Purchase Order {po_no}, dated {st.bd(po_date)}."]) + "\n\n")
    if rng.random() < 0.5 or any(it.price != it.quoted for it in items):
        po_body += "Order details:\n" + numbered(active()) + "\n\n"
    else:
        po_body += f"Items, qty and rates as per quote{' ' + quote_ref if has_quote_ref else ''}.\n"
    po_body += f"Delivery {city} by {st.bd(deliv)}." + (f" Advance {advance}%." if advance and rng.random() < 0.7 else "") + \
        f" Payment {terms}.\n\nPls acknowledge.\n\n" + sign(True)
    mails.append((True, po_date, f"{po_no} against {qref_txt}", po_body))
    ack = (f"{greet(True)}\n\nRecd {po_no}, thx. Order confirmed. Will dispatch to meet {city} delivery on {st.bd(deliv)}."
           + (f" Pls arrange {advance}% advance." if advance and rng.random() < 0.5 else "") + "\n\n" + sign(False, full=False))
    if st.quote_replies:
        ack += "\n\n" + "\n".join("> " + l if l else ">" for l in po_body.split("\n")[2:6])
    mails.append((False, tick(0, 1), f"RE: {po_no} against {qref_txt}", ack))

    limit[0] = deliv - dt.timedelta(days=3)
    cur_po = po_no
    cancelled_po = None
    declined_once = False
    revised = False

    # ---- mutation events
    n_events = rng.choice([0, 1, 1, 2, 2, 3, 3, 4])
    ev_pool = ["cancel", "qty", "price", "deliv", "deliv_declined", "po_replace", "fwd"]
    for _ in range(n_events):
        if len(mails) >= 10:
            break
        ev = rng.choice(ev_pool)
        act = active()
        if ev == "cancel" and len(act) >= 3:
            it = rng.choice(act)
            mails.append((True, tick(2, 8), f"{cur_po} - cancel item",
                          f"{greet(False)}\n\nPls note {rng.choice(['site has arranged this locally', 'requirement has been dropped', 'budget constraints'])}. Kindly cancel below line from {cur_po}:\n\n"
                          f"{ref(it)} - {_qty(it.qty)} {it.uom} @ {st.money(it.price)}\n\nAll other items, qty, rates and delivery date remain same. Pls confirm.\n\n" + sign(True, full=False)))
            it.cancelled = True
            body = f"{greet(True)}\n\nNoted. {it.desc} cancelled from {cur_po}."
            if rng.random() < 0.6:
                body += "\n\nBalance items to be supplied:\n" + numbered(active())
            mails.append((False, tick(0, 2), f"RE: {cur_po} - cancel item", body + "\n\n" + sign(False, full=False)))
        elif ev == "qty" and act:
            it = rng.choice(act)
            newq = it.qty + rng.choice([-1, 1]) * max(1, int(it.qty * rng.choice([0.1, 0.2, 0.25, 0.5])))
            if newq <= 0 or newq == it.qty:
                continue
            mails.append((True, tick(1, 6), f"{cur_po} - qty revision",
                          f"{greet(False)}\n\nPls {'increase' if newq > it.qty else 'reduce'} qty of {ref(it)} from {_qty(it.qty)} {it.uom} to {_qty(newq)} {it.uom}. Rate unchanged.\n\n" + sign(True, full=False)))
            if rng.random() < 0.2:  # supplier counter-proposes different qty, buyer accepts
                newq2 = newq + (5 if newq > it.qty else -1)
                if newq2 > 0 and newq2 != it.qty:
                    mails.append((False, tick(0, 2), f"RE: {cur_po} - qty revision",
                                  f"{greet(True)}\n\nWe pack in lots, can supply {_qty(newq2)} {it.uom} of {it.desc} instead of {_qty(newq)}. Pls confirm.\n\n" + sign(False, full=False)))
                    mails.append((True, tick(0, 1), f"RE: {cur_po} - qty revision",
                                  f"{greet(False)}\n\nOk, {_qty(newq2)} {it.uom} is fine.\n\n" + sign(True, full=False)))
                    newq = newq2
            else:
                mails.append((False, tick(0, 2), f"RE: {cur_po} - qty revision",
                              f"{greet(True)}\n\nNoted, {it.desc} revised to {_qty(newq)} {it.uom} at the same rate.\n\n" + sign(False, full=False)))
            it.qty = newq
        elif ev == "price" and act:
            renegotiate(False)
        elif ev == "deliv" and not revised:
            nd = deliv + dt.timedelta(days=rng.randint(5, 20))
            limit[0] = nd - dt.timedelta(days=3)
            mails.append((False, tick(2, 10), f"{cur_po} - delivery date revision",
                          f"{greet(True)}\n\nDue to delay at our end we will not make {st.bd(deliv)}. Request to revise delivery at {city} to {st.bd(nd)}. Pls confirm.\n\n" + sign(False, full=False)))
            mails.append((True, tick(0, 2), f"RE: {cur_po} - delivery date revision",
                          f"{greet(False)}\n\nOk, accepted. Revised delivery at {city} {st.bd(nd)} under {cur_po}. No further slippage pls.\n\n" + sign(True, full=False)))
            initial_deliv, deliv, revised = deliv, nd, True
        elif ev == "deliv_declined" and not declined_once:
            declined_once = True
            nd = deliv - dt.timedelta(days=rng.randint(3, 10))
            if nd <= day[0] + dt.timedelta(days=3):
                continue
            mails.append((True, tick(1, 5), f"{cur_po} - earlier delivery?",
                          f"{greet(False)}\n\nIs it possible to advance delivery to {st.bd(nd)}? Site work is ahead of schedule.\n\n" + sign(True, full=False)))
            mails.append((False, tick(0, 2), f"RE: {cur_po} - earlier delivery?",
                          f"{greet(True)}\n\nSorry, not possible. We will stick to {st.bd(deliv)} as committed.\n\n" + sign(False, full=False)))
        elif ev == "po_replace" and cancelled_po is None:
            new_po = f"PO/{po_no.split('/')[1]}/{rng.randint(100, 9999)}"
            if new_po == cur_po:
                continue
            body = (f"{greet(False)}\n\n{cur_po} stands cancelled " +
                    rng.choice(["due to an internal numbering issue", "as our system requires reissue", "for internal reasons"]) +
                    f". PFA {new_po} which replaces it, same items, rates, delivery and terms.")
            if rng.random() < 0.5:
                body += "\n\nItems:\n" + numbered(active())
            mails.append((True, tick(1, 4), f"{new_po} - replaces cancelled {cur_po}", body + "\n\n" + sign(True)))
            mails.append((False, tick(0, 1), f"RE: {new_po} - replaces cancelled {cur_po}",
                          f"{greet(True)}\n\nRecd {new_po}, all ok. Have closed {cur_po} in our system.\n\n" + sign(False, full=False)))
            cancelled_po, cur_po = cur_po, new_po
        elif ev == "fwd":
            src = rng.choice(mails[1:])
            body = (f"{s_first},\n\n" + rng.choice(["Resending below for your reference, pls note and plan accordingly.",
                                                     "FYI - forwarding the earlier mail again as discussed on call.",
                                                     "Pls refer below trail."]) + "\n\n---------- Forwarded message ---------\n"
                    f"Date: {st.hdr_date(src[1], rng)}\nSubject: {src[2]}\n\n" + src[3])
            mails.append((True, tick(0, 2), f"Fwd: {src[2]}", body))

    # ---- optional final summary
    if len(mails) <= 12 and rng.random() < 0.45:
        body = (f"{greet(True)}\n\nFor good order, the final position under {cur_po} is as follows:\n\n" + numbered(active()) +
                f"\n\nDelivery location: {city}\nDelivery date: {st.bd(deliv)}\nPayment terms: {terms}" +
                (f", with an advance of {advance}%" if advance else "") + "\n\n" + sign(False))
        mails.append((False, tick(1, 3), f"{cur_po} - final position", body))

    # ---- render
    parts = []
    last = (None, 0)
    for from_buyer, d, subject, body in mails:
        mins = rng.randint(8 * 60, 12 * 60) if last[0] != d else min(last[1] + rng.randint(25, 300), 23 * 60 + 50)
        mins -= mins % 5 if rng.random() < 0.6 else 0
        last = (d, mins)
        hm = divmod(mins, 60)
        fn, fm = (f"{b_first} {b_last}", b_mail) if from_buyer else (f"{s_first} {s_last}", s_mail)
        tn, tm = (f"{s_first} {s_last}", s_mail) if from_buyer else (f"{b_first} {b_last}", b_mail)
        parts.append(f"From: {fn} <{fm}>\nTo: {tn} <{tm}>\nDate: {st.hdr_date(d, rng, hm)}\nSubject: {subject}\n\n{body}")
    context = st.sep.join(parts) if st.sep != "\n\n" else "\n\n\n".join(parts)

    # ---- answers
    act = active()
    canc = [it for it in items if it.cancelled]
    order_value = sum(it.qty * it.price for it in act)
    total_units = sum(it.qty for it in act)
    canc_value = sum(it.qty * it.price for it in canc)
    saving = sum((it.quoted - it.price) * it.qty for it in act)
    changed = sum(1 for it in act if it.changed())
    top = max(act, key=lambda it: it.price)
    if sum(1 for it in act if it.price == top.price) > 1:
        top = None

    G = "analysis"
    fields = [
        Field(["days_order_to_delivery", "lead_time_days"], "Days from the order date to the final delivery date.", "integer",
              (deliv - order_date).days, G),
        Field(["total_units", "total_final_quantity"], "Sum of the final quantities of items not cancelled.", "number", total_units, G),
        Field(["cancelled_items_value", "value_of_cancelled_items"],
              "Value in INR of the items that were cancelled, at the quantity and price agreed before cancellation; 0 if none.",
              "number", canc_value, G),
        Field(["items_cancelled", "cancelled_item_count"], "Number of items cancelled during the thread.", "integer", len(canc), G),
        Field(["discount_won", "renegotiation_saving"],
              "Total saving from renegotiated unit prices: (quoted price - final price) x final quantity, summed; 0 if none.",
              "number", saving, G),
        Field(["changed_item_count", "items_changed"],
              "Number of items (not cancelled) whose quantity or unit price changed during the thread.", "integer", changed, G),
        Field(["order_value_inr", "final_order_value"],
              "Value of the final order in INR: sum of final quantity x final unit price over items not cancelled.", "number",
              order_value, G),
        Field(["highest_priced_item", "most_expensive_item"],
              "Description, exactly as written, of the item not cancelled with the highest final unit price.", "string",
              top.desc if top else None, G, weight=1.0 if top else 0.0),
        Field(["quotation_ref", "quote_number"], "The supplier's quotation number.", "string", quote_ref if has_quote_ref else None),
        Field(["cancelled_po_number", "superseded_po_number"], "An earlier purchase order number that was cancelled and replaced, if any.",
              "string", cancelled_po),
        Field(["delivery_date", "final_delivery_date"], "Delivery date as finally agreed (after any revision),", "date", deliv),
        Field(["advance_percent", "advance_payment_percent"], "Advance payment as a percentage (e.g. 20 for 20%).", "number", advance),
        Field(["initial_delivery_date", "original_delivery_date"], "The earlier delivery date, only if it was later revised;", "date",
              initial_deliv),
        Field(["po_number", "purchase_order_number"], "The buyer's purchase order number in force at the end of the thread (not a cancelled one).",
              "string", cur_po),
        Field(["ship_to_city", "delivery_city"], "City the goods are to be delivered to.", "string", city),
        Field(["order_date", "po_date"], "Date the order was placed,", "date", order_date),
    ]
    if cancelled_po is not None:
        # order date is ambiguous once the PO was reissued; don't ask about it
        fields = [f for f in fields if f.names[0] not in ("order_date", "days_order_to_delivery")]
    # party fields (one party, always nested to stay unambiguous)
    party = None
    if rng.random() < 0.3:
        if rng.random() < 0.65:
            party = (rng.choice(["customer", "purchaser", "buyer"]), b_co, f"{b_first} {b_last}", b_phone, b_mail)
        else:
            party = (rng.choice(["seller", "supplier"]), s_co, f"{s_first} {s_last}", s_phone, s_mail)
        gname, co, nm, ph, em = party
        fields += [
            Field(["company", "company_name"], "Company name exactly as written.", "string", co, gname),
            Field(["contact_name"], "Contact person's full name.", "string", nm, gname),
            Field(["phone", "phone_number"], "Phone number exactly as written.", "string", ph, gname),
            Field(["email", "email_address"], "Contact person's email address.", "string", em, gname),
        ]
    fields = [f for f in fields if f.weight > 0]

    # ---- v2: one optional array field (~40% of records), values in document (first-listed) order
    must = None
    if rng.random() < 0.4:
        D = ("description", "item", "item_description")
        opts = []
        fin_sub = [(list(D), "Item description exactly as written.", "string"),
                   (["final_quantity", "quantity", "qty"], "Final agreed quantity.", "number"),
                   (["final_unit_price", "unit_price", "rate"], "Final agreed unit price in INR.", "number"),
                   (["line_value", "amount", "line_total"], "Final quantity x final unit price in INR.", "number"),
                   (["unit", "uom"], "Unit of measure exactly as written.", "string")]
        k = rng.randint(2, 5)
        chosen = [fin_sub[0]] + rng.sample(fin_sub[1:], k - 1)
        opts.append(Field(["final_items", "order_lines", "confirmed_items"],
                          rng.choice(["Items in the final order (not cancelled).",
                                      "Line items still in the order at the end of the thread, excluding cancelled ones."]),
                          "array", [{"description": it.desc, "final_quantity": it.qty, "final_unit_price": it.price,
                                     "line_value": it.qty * it.price, "unit": it.uom} for it in act], items=chosen))
        opts.append(Field(["cancelled_items", "dropped_items"], "Items cancelled during the thread.", "array",
                          [{"description": it.desc, "quantity": it.qty, "unit_price": it.price} for it in canc],
                          items=[(list(D), "Item description exactly as written.", "string"),
                                 (["quantity", "qty"], "Quantity agreed before cancellation.", "number"),
                                 (["unit_price", "rate"], "Unit price in INR agreed before cancellation.", "number")]))
        pc = [it for it in act if it.price != it.quoted]
        opts.append(Field(["price_changes", "renegotiated_items"],
                          "Items (not cancelled) whose unit price changed from the quotation.", "array",
                          [{"description": it.desc, "quoted_price": it.quoted, "final_price": it.price} for it in pc],
                          items=[(list(D), "Item description exactly as written.", "string"),
                                 (["quoted_price", "original_price"], "Unit price in INR in the supplier's quotation.", "number"),
                                 (["final_price", "revised_price"], "Final agreed unit price in INR.", "number")]))
        opts.append(Field(["quoted_items", "quotation_lines"], "Items as quoted in the supplier's quotation.", "array",
                          [{"description": it.desc, "quantity": it.orig_qty, "unit_price": it.quoted} for it in items],
                          items=[(list(D), "Item description exactly as written.", "string"),
                                 (["quantity", "qty"], "Quantity in the quotation.", "number"),
                                 (["unit_price", "rate"], "Quoted unit price in INR.", "number")]))
        arr = rng.choices(opts, weights=[5, 2, 2, 1])[0]
        if not arr.value and rng.random() < 0.75:
            arr = opts[0]
        fields.append(arr)
        must = [arr.names[0]]

    question = rng.choice(QUESTIONS)
    party_names = {"company", "company_name", "contact_name", "phone", "phone_number", "email", "email_address"}
    sub = random.Random(rng.random())
    for _ in range(30):
        rec = build_record(fields, sub, context=context, question=question, source_category="email",
                           layout="order_thread", n_min=4, n_max=11, must=must)
        sch = json.loads(rec["json_schema"])
        if party is None:
            break
        top_keys = set(sch["properties"])
        from gen.common import camel
        flat_party = any(k in top_keys or camel(k) in top_keys for k in party_names) or \
            any(k.startswith(party[0]) and sch["properties"][k].get("type") != "object" for k in top_keys) or \
            any(k.startswith(camel(party[0])) and sch["properties"][k].get("type") != "object" for k in top_keys)
        if not flat_party:
            break
    else:
        fields = [f for f in fields if f.group != party[0]]
        rec = build_record(fields, sub, context=context, question=question, source_category="email",
                           layout="order_thread", n_min=4, n_max=11, must=must)
        sch = json.loads(rec["json_schema"])
    # nicer group descriptions for party groups
    changed_desc = False
    for k, v in sch["properties"].items():
        if v.get("type") == "object" and party and k.lower().startswith(party[0][:4]):
            v["description"] = ("The buying company and its contact person." if party[1] == b_co
                                else "The supplying company and its contact person.")
            changed_desc = True
    if changed_desc:
        rec["json_schema"] = json.dumps(sch)
    return rec


if __name__ == "__main__":
    import sys
    r = generate(random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
    print(r["context"])
    print("\nQ:", r["question"])
    print("SCHEMA:", r["json_schema"])
    print("GT:", r["ground_truth"])
