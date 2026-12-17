"""Synthetic phone-call transcripts (order_call / support_call) with computed labels.

Labels come from the simulated underlying order/complaint, never from the noisy
transcript text, but every number needed is stated (digits or words) in the
transcript so the answer is recoverable.
"""
from __future__ import annotations

import datetime as dt
import random

from gen.common import (CITIES, ITEMS, Field, build_record, company, person, FIRST, LAST)

# ---------------------------------------------------------------- number words
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _w100(n):
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + ("-" + ONES[o] if o else "")


def _w1000(n):
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(ONES[h] + " hundred")
    if r:
        parts.append(_w100(r))
    return " ".join(parts) if parts else "zero"


def words_in(n: int) -> str:
    """Indian-system number words (lakh/crore)."""
    if n == 0:
        return "zero"
    parts = []
    cr, n = divmod(n, 10_000_000)
    lk, n = divmod(n, 100_000)
    th, n = divmod(n, 1000)
    if cr:
        parts.append(_w1000(cr) + " crore")
    if lk:
        parts.append(_w100(lk) + " lakh")
    if th:
        parts.append(_w100(th) + " thousand")
    if n:
        parts.append(_w1000(n))
    return " ".join(parts)


def plural(unit: str, q: int) -> str:
    if q == 1 or unit.endswith("s"):
        return unit
    return unit + ("es" if unit.endswith(("x", "ch", "sh")) else "s")


def ordinal(d: int) -> str:
    suf = "th" if 11 <= d % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return f"{d}{suf}"


def say_date(d: dt.date, rng) -> str:
    f = rng.choice(["ord", "ord_of", "month_first", "ord_no_year"])
    if f == "ord":
        return f"{ordinal(d.day)} {d.strftime('%B')} {d.year}"
    if f == "ord_of":
        return f"the {ordinal(d.day)} of {d.strftime('%B')} {d.year}"
    if f == "month_first":
        return f"{d.strftime('%B')} {ordinal(d.day)}, {d.year}"
    return f"{ordinal(d.day)} {d.strftime('%B')} {d.year}"


def say_qty(q: int, rng) -> str:
    if q == 12 and rng.random() < 0.4:
        return rng.choice(["one dozen", "a dozen"])
    if q <= 20 and rng.random() < 0.5:
        return words_in(q)
    return str(q)


def say_price(p: int, rng) -> str:
    r = rng.random()
    if p >= 100_000 and p % 1000 == 0 and r < 0.35:
        return words_in(p) + " rupees"
    if r < 0.25:
        return f"RS. {p}"
    if r < 0.45:
        return f"Rs. {p:,}"
    if r < 0.6 and p < 1000:
        return f"{words_in(p)} rupees"
    return f"{p:,} rupees"


def say_amount(a: int, rng) -> str:
    r = rng.random()
    if r < 0.3:
        return f"{a:,} rupees"
    if r < 0.5:
        return f"Rs. {a:,}"
    if r < 0.65:
        return f"RS. {a}"
    if r < 0.8 and a % 250 == 0:
        return words_in(a) + " rupees"
    return f"{a:,}"


def say_digits(s: str, rng) -> str:
    r = rng.random()
    if r < 0.4:
        return s
    if r < 0.7 and len(s) >= 5:
        return f"{int(s):,}. That's {s}"
    return " ".join(s) + f". {s}"


# ---------------------------------------------------------------- ASR noise
CONFUSE = {"Rupees": "rupee", "ma'am": "mom", "pieces": "pins", "oil": "coil", "cable": "cabal", "screw": "crew",
           "invoice": "in voice", "customer ID": "customer Eid", "order": "odor", "granite": "granit",
           "delivery": "delivering", "warehouse": "where house", "pipe": "pipes", "service": "services",
           "tray": "trey", "the": "that", "credit note": "credit not", "Okay": "Ok"}


def asr_noise(text: str, rng, p=0.06) -> str:
    out = []
    for w in text.split(" "):
        if rng.random() < p * 0.35:
            continue_w = w
            for k, v in CONFUSE.items():
                if w.lower() == k.lower():
                    continue_w = v
                    break
            out.append(continue_w)
        elif rng.random() < p * 0.15 and w.endswith((".", ",")) and not any(c.isdigit() for c in w):
            out.append(w[:-1])
        else:
            out.append(w)
    return " ".join(out)


def mangle_name(name: str, rng) -> str:
    """Spoken item name variant (lower-case, drop spec words)."""
    words = name.replace("(", "").replace(")", "").split()
    if rng.random() < 0.5 and len(words) > 3:
        keep = max(2, len(words) - rng.randint(1, 3))
        words = words[:keep]
    s = " ".join(words)
    return s.lower() if rng.random() < 0.6 else s


# ---------------------------------------------------------------- transcript
class Transcript:
    def __init__(self, rng, agent_label, cust_label, ts=True):
        self.rng = rng
        self.lines = []
        self.t = 0
        self.lab = {"A": agent_label, "C": cust_label}
        self.ts = ts

    def say(self, who, text, clean=False):
        if not clean:
            text = asr_noise(text, self.rng)
        stamp = f"[{self.t // 60}:{self.t % 60:02d}] " if self.ts else ""
        self.lines.append([stamp, self.lab[who], text])
        self.t += max(2, int(len(text.split()) / 2.6) + self.rng.randint(0, 3))

    def render(self):
        rng = self.rng
        lines = [list(x) for x in self.lines]
        # diarisation drift: move tail words of a turn into the next turn
        for i in range(len(lines) - 1):
            if rng.random() < 0.08:
                ws = lines[i][2].split(" ")
                if len(ws) > 6:
                    k = rng.randint(1, 3)
                    # never split a number off its context
                    numw = set(ONES) | set(TENS) | {"hundred", "thousand", "lakh", "dozen"}
                    if not any(any(c.isdigit() for c in w) or w.strip(".,").lower() in numw or "-" in w for w in ws[-k:]):
                        lines[i][2] = " ".join(ws[:-k])
                        lines[i + 1][2] = " ".join(ws[-k:]) + " " + lines[i + 1][2]
        return "\n".join(f"{s}{lab}: {txt}" for s, lab, txt in lines)


def labels(rng, n_extra=0):
    style = rng.choices(["spk", "spk1", "role", "S"], weights=[6, 2, 1, 1])[0]
    agent_first = rng.random() < 0.85
    if style == "spk":
        a, c = ("SPEAKER_00", "SPEAKER_01") if agent_first else ("SPEAKER_01", "SPEAKER_00")
    elif style == "spk1":
        a, c = ("Speaker 1", "Speaker 2") if agent_first else ("Speaker 2", "Speaker 1")
    elif style == "role":
        a, c = "Agent", "Customer"
    else:
        a, c = "S1", "S2"
    return a, c


def relative_delivery(today: dt.date, rng):
    """Return (spoken phrase, date)."""
    k = rng.choice(["weeks", "days", "next_wd", "explicit"])
    if k == "weeks":
        n = rng.randint(1, 4)
        return f"{ONES[n] if rng.random() < 0.7 else n} week{'s' if n > 1 else ''} from today", today + dt.timedelta(weeks=n)
    if k == "days":
        n = rng.choice([5, 7, 8, 10, 12, 14, 15, 18, 20, 21, 25, 30])
        return f"{n if rng.random() < 0.6 else ONES[n] if n < 20 else n} days from today", today + dt.timedelta(days=n)
    if k == "next_wd":
        wd = rng.randint(0, 4)
        name = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][wd]
        delta = (wd - today.weekday()) % 7
        delta = delta + 7 if delta == 0 else delta
        d = today + dt.timedelta(days=delta + 7)  # "Monday after next" style, unambiguous
        return f"{name} after next, that's {say_date(d, rng)}", d
    d = today + dt.timedelta(days=rng.randint(6, 35))
    return say_date(d, rng), d


SMALL_TALK = [
    ("How are you? Busy day?", "Very busy, don't ask. Year-end closing is going on."),
    ("How's the weather over there? It's been blazing here all week.", "Same here, very hot. Okay, shall we start?"),
    ("Bit of a rainy morning on our side. How is it where you are?", "Pouring since last night. Anyway."),
    ("Long time! How is the new office?", "Settling in, still boxes everywhere."),
    ("Happy Diwali in advance, sir.", "Thank you, same to you. Busy season."),
]


HOLDS = [
    ("Can you hold for a minute? I'm just checking with the warehouse.", "Sure, take your time.",
     "Thanks for holding. Okay, I'm back. Sorry about that, the system was slow."),
    ("One second, my screen just froze. Let me refresh.", "No problem.",
     "Okay, it's back now. Sorry, the network here is very patchy today."),
    ("Please stay on the line, I'm transferring the details to my supervisor's screen.", "Okay.",
     "Yes, I'm here. He has approved it, we can continue."),
]
CHATTER = [
    ("By the way, did the last consignment reach on time?", "Yes, yes, no issues with that one. The driver was very polite also."),
    ("Are you still using the same email for invoices?", "Yes, same accounts email. Please mark my manager in copy."),
    ("Sorry, there's a lot of noise on my side, we're shifting desks today.", "It's fine, I can hear you clearly."),
    ("Is this the same GST number as before, the one on file?", "Yes, nothing has changed there."),
    ("Let me just note down a callback number in case we get disconnected.", "Use the office landline, it's on your records."),
    ("Our new catalogue is out, should I send you a copy?", "Sure, send it on WhatsApp. I'll go through it later."),
]


def filler(T, rng, k):
    """k extra non-numeric turns (hold / chatter / small talk) to lengthen the call."""
    for _ in range(k):
        r = rng.random()
        if r < 0.35:
            a1, c1, a2 = rng.choice(HOLDS)
            T.say("A", a1)
            T.say("C", c1)
            T.t += rng.randint(20, 75)
            T.say("A", a2)
        elif r < 0.75:
            q, a = rng.choice(CHATTER)
            T.say("A", q)
            T.say("C", a)
        else:
            q, a = rng.choice(SMALL_TALK)
            T.say("A", q)
            T.say("C", a)


ITEM_NAME = (["item", "item_name", "description", "product"], "Item name as said on the call", "string")


def participants_field(rng, a_lab, c_lab, agent, cust_name, agent_first=True):
    order = [(a_lab, "agent", agent), (c_lab, "customer", cust_name)]
    val = [{"speaker_label": lab, "role": role, "name": nm} for lab, role, nm in order]
    items = [(["speaker_label", "speaker", "speaker_id"], "Speaker label exactly as written in the transcript", "string"),
             (["role", "speaker_role"], "Role on the call: agent or customer", "string")]
    if rng.random() < 0.7:
        items.append((["name", "speaker_name"], "Name the speaker gave on the call", "string"))
    return Field(["participants", "speakers", "call_participants"], "Each distinct speaker on the call, in order of first appearance",
                 "array", val, items=items)


def _today(rng):
    return dt.date(2025, 6, 1) + dt.timedelta(days=rng.randint(0, 560))


# ---------------------------------------------------------------- order call
def order_call(rng):
    today = _today(rng)
    agent = rng.choice(FIRST)
    supplier = company(rng)
    cust_name = person(rng)
    cust_co = company(rng)
    city = rng.choice(CITIES)[0]
    a_lab, c_lab = labels(rng)
    T = Transcript(rng, a_lab, c_lab, ts=rng.random() < 0.9)
    sir = rng.choice(["ma'am", "sir"])

    T.say("A", rng.choice([f"Good morning, {supplier}, {agent} speaking.",
                           f"Thank you for calling {supplier}. This is {agent}. How can I help you?",
                           f"Hello, {supplier} sales desk, {agent} here."]))
    states_co = rng.random() < 0.8
    T.say("C", f"Hi {agent}, this is {cust_name}" + (f" calling from {cust_co}." if states_co else ".")
          + " I need to place an order.")
    if rng.random() < 0.6:
        q, a = rng.choice(SMALL_TALK)
        T.say("A", q)
        T.say("C", a)
    states_date = rng.random() < 0.9
    if states_date:
        T.say("A", rng.choice([f"Sure. Let me open a new order. Today is {say_date(today, rng)}. Go ahead, {sir}.",
                               f"One second, opening a fresh order sheet, dated {say_date(today, rng)}. Go ahead.",
                               f"Okay, for my records today is {say_date(today, rng)}. What do you need?"]))
    else:
        T.say("A", f"Sure, go ahead, {sir}.")

    n = rng.randint(3, 7)
    items = []
    for desc, _hsn, uom, (lo, hi), _g in rng.sample(ITEMS, n):
        price = rng.randint(lo, hi)
        if price > 1000:
            price = round(price, -rng.choice([0, 1, 2]))
        qty = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100, 120, 150, 200])
        items.append({"name": desc, "spoken": mangle_name(desc, rng), "uom": uom.lower(), "q0": qty, "q": qty,
                      "p0": price, "p": price, "dropped": False})

    for idx, it in enumerate(items):
        unit = it["uom"] if it["uom"] not in ("nos", "pcs") else "piece"
        lead = "First" if idx == 0 else ("And last" if idx == len(items) - 1 and rng.random() < 0.5 else rng.choice(['Next', 'Then', 'And']))
        if rng.random() < 0.5:
            T.say("C", f"{lead}, {it['spoken']}. {say_qty(it['q0'], rng)} {plural(unit, it['q0'])}.")
            T.say("A", f"{it['spoken'].capitalize()}, that's {say_price(it['p0'], rng)} per {unit}. Noted.")
        else:
            T.say("C", f"{'First' if idx == 0 else rng.choice(['Next is', 'Then', 'I also need'])} {it['spoken']}. What's the rate?")
            T.say("A", f"{say_price(it['p0'], rng)} per {unit}, {sir}. How many?")
            T.say("C", f"{say_qty(it['q0'], rng)}.")
        # discount negotiation
        if rng.random() < 0.18:
            new = it["p0"] - max(1, round(it["p0"] * rng.choice([0.02, 0.03, 0.05, 0.08, 0.1])))
            T.say("C", "Hmm, that's on the higher side. Can you do something there? We order regularly.")
            T.say("A", f"Let me check. Okay, for you I can bring it down from {it['p0']:,} to {new:,} rupees per {unit}.")
            T.say("C", "That works. Thank you.")
            it["p"] = new

    # later corrections
    live = lambda: [x for x in items if not x["dropped"]]
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3])):
        it = rng.choice(live())
        r = rng.random()
        if r < 0.35 and len(live()) > 2:
            it["dropped"] = True
            T.say("C", f"Wait, actually, the {it['spoken']}, drop that. {rng.choice(['We already have stock.', 'Site team sourced it locally.', 'Budget is not approved.'])}")
            T.say("A", f"Okay, removing the {it['spoken']} from the order completely.")
        else:
            newq = max(1, it["q"] + rng.choice([-5, -2, -1, 1, 2, 5, 10, -10]))
            if newq == it["q"]:
                continue
            T.say("C", f"Sorry, one change. The {it['spoken']}, make it {say_qty(newq, rng)} instead of {say_qty(it['q'], rng)}.")
            T.say("A", f"No problem, {it['spoken']} changed from {it['q']} to {newq}.")
            it["q"] = newq

    filler(T, rng, rng.choice([1, 2, 2, 3]))
    if rng.random() < 0.45:
        fin_now = [x for x in items if not x["dropped"]]
        if rng.random() < 0.5:
            rb = "; ".join(f"{x['spoken']}, {x['q']}" for x in fin_now)
        else:
            rb = "; ".join(x["spoken"] for x in fin_now)
        T.say("A", f"Let me read back the order once. {rb}. Correct?", clean=True)
        T.say("C", rng.choice(["Yes, that's right.", "Correct.", "Yes, all good."]))
    T.say("C", f"Delivery to {city}" + rng.choice([", the new site.", ", same address as last time.", "."]))
    requested = None
    if rng.random() < 0.55:
        req = today + dt.timedelta(days=rng.randint(4, 20))
        T.say("A", f"{city}, okay. And when do you need it?")
        T.say("C", f"By {say_date(req, rng)}. Latest.")
        if rng.random() < 0.6:
            phrase, deliv = relative_delivery(today, rng)
            while deliv <= req:
                phrase, deliv = relative_delivery(today, rng)
            T.say("A", f"{sir.capitalize()}, honestly that's tough, dispatch is backed up. I can't commit to that date.")
            T.say("C", "What's the best you can do?")
            T.say("A", f"Realistically, {phrase}. That I can promise.")
            T.say("C", "Fine, okay. Please don't slip on that.")
            requested = req
        else:
            T.say("A", f"{say_date(req, rng)}, yes, that should be fine.")
            deliv = req
    else:
        phrase, deliv = relative_delivery(today, rng)
        T.say("A", f"{city}, okay. We can deliver {phrase}.")
        T.say("C", "That works.")
    if not states_date and rng.random() < 0.99:
        # still need today's date for relative computations -> state it later
        T.say("A", f"I'm logging this order under today, {say_date(today, rng)}.")

    adv_pct = None
    if rng.random() < 0.5:
        adv_pct = rng.choice([10, 15, 20, 25, 30, 50])
        T.say("A", f"For an order this size we will need {adv_pct}% advance, {sir}." if rng.random() < 0.6 else
              f"We'll need {words_in(adv_pct)} percent advance on this one.")
        T.say("C", "Yes, I know. Accounts will send it.")
    else:
        T.say("A", "And payment, same as before?")
        T.say("C", rng.choice(["Yes, NEFT.", "Cheque, yes.", "Cash on delivery.", "Thirty days credit as usual."]))

    filler(T, rng, rng.choice([1, 2, 2, 3]))
    oid = str(rng.randint(10000, 99999))
    T.say("C", "Give me the order number.")
    if rng.random() < 0.35:
        wrong = list(oid)
        i = rng.randint(0, 3)
        wrong[i], wrong[i + 1] = wrong[i + 1], wrong[i]
        wrong = "".join(wrong)
        if wrong == oid:
            wrong = str(int(oid) + 10) if int(oid) < 99980 else str(int(oid) - 10)
        T.say("A", f"Sure, it's {say_digits(wrong, rng)}.")
        T.say("C", f"{wrong}, okay.")
        T.say("A", f"Sorry, sorry, I read it wrong. It's not {wrong}. It's {oid}. {oid}.")
    else:
        T.say("A", f"Your order number is {say_digits(oid, rng)}.")
    T.say("C", rng.choice(["Okay, got it. That's all.", "Noted. Thank you.", "Okay, I've written it down. Bye."]))
    T.say("A", rng.choice(["Thank you, have a good day. Bye.", "I'll send the confirmation on email. Bye.", "Thanks, bye."]))

    fin = live()
    total = sum(x["q"] * x["p"] for x in fin)
    saving = sum((x["p0"] - x["p"]) * x["q"] for x in fin)
    adv = None if adv_pct is None else total * adv_pct / 100
    G = "analysis"
    fields = [
        Field(["final_item_count", "items_ordered"], "Number of items in the final order (after any dropped).", "integer", len(fin), G, 2),
        Field(["total_quantity", "total_units"], "Sum of the final quantities of the items ordered.", "number", sum(x["q"] for x in fin), G, 2),
        Field(["discount_saving", "saving_from_discount"], "Saving from discounts agreed on the call: (quoted price - final price) x final quantity, summed; 0 if none.", "number", saving, G, 2),
        Field(["days_until_delivery", "lead_time_days"], "Days from the call date to the agreed delivery date.", "integer", (deliv - today).days, G, 2),
        Field(["order_total", "order_value_inr"], "Value of the final order in INR: sum of final quantity x final unit price over items not dropped.", "number", total, None, 1.5),
        Field(["advance_inr", "advance_amount"], "Advance payable in INR: the advance percentage of the order value.", "number", adv, G, 1.5),
        Field(["date_of_call", "call_date"], "Date of the call,", "date", today),
        Field(["ship_to_city", "delivery_city"], "City the goods are to be delivered to.", "string", city),
        Field(["delivery_date"], "Delivery date finally agreed,", "date", deliv),
        Field(["requested_delivery_date"], "The date the customer first asked for, only if it could not be met;", "date", requested),
        Field(["agent_name", "representative"], "First name of the supplier's agent.", "string", agent),
        Field(["order_id"], "Order number the agent gave, digits only.", "string", oid),
        Field(["advance_payment_percent"], "Advance payment as a percentage (e.g. 20 for 20%).", "number", adv_pct),
        Field(["supplier"], "The supplier company that answered the call.", "string", supplier, None, 0.5),
        Field(["company"], "Customer's company name exactly as said.", "string", cust_co if states_co else None, "customer", 0.5),
    ]
    # array fields (one is attached per record by generate(), ~40% of records)
    sub = [ITEM_NAME,
           (["quantity", "qty", "final_quantity"], "Final quantity ordered", "number"),
           (["unit_price", "rate", "final_unit_price"], "Final unit price in INR agreed on the call", "number"),
           (["discount_agreed", "discounted"], "Whether a discount was agreed on this item", "boolean")]
    pick = [sub[0]] + rng.sample(sub[1:], rng.randint(1, 3))
    canon = {"item": "spoken", "quantity": "q", "unit_price": "p"}
    arrays = [Field(["items_ordered", "order_items", "final_items", "line_items"],
                    "Items in the final order (dropped items excluded), in the order they were first mentioned",
                    "array", [{"item": x["spoken"], "quantity": x["q"], "unit_price": x["p"], "discount_agreed": x["p"] != x["p0"]}
                              for x in fin], items=pick),
              Field(["dropped_items", "removed_items"], "Items the customer dropped from the order during the call",
                    "array", [{"item": x["spoken"], "original_quantity": x["q"]} for x in items if x["dropped"]],
                    items=[ITEM_NAME, (["original_quantity", "quantity"], "Quantity before it was dropped", "number")][:rng.randint(1, 2)]),
              participants_field(rng, a_lab, c_lab, agent, cust_name)]
    return T.render(), fields, arrays


# ---------------------------------------------------------------- support call
COMPLAINTS = {
    "Short delivery": "We've been billed for the full order, but a few items never reached us.",
    "Wrong item delivered": "Some of the items that came are not what we ordered.",
    "Damaged goods": "A few items arrived damaged, the packaging was crushed.",
    "Duplicate charge": "Some lines have been billed twice on the invoice.",
    "Overcharged": "The rates applied are higher than what we agreed.",
}
MODES = ["Credit note", "Bank transfer", "UPI refund", "Adjustment in next invoice"]


def support_call(rng):
    today = _today(rng)
    agent = rng.choice(FIRST)
    supplier = company(rng)
    cust_name = person(rng)
    cust_co = company(rng)
    a_lab, c_lab = labels(rng)
    T = Transcript(rng, a_lab, c_lab, ts=rng.random() < 0.9)
    sir = rng.choice(["ma'am", "sir"])
    ctype = rng.choice(list(COMPLAINTS))
    cid = str(rng.randint(100000, 999999))
    inv = str(rng.randint(10000, 99999))
    inv_date = today - dt.timedelta(days=rng.randint(3, 45))
    bill = rng.randint(40, 400) * 250

    T.say("A", f"Good morning, thank you for calling {supplier} customer support. This is {agent}. How can I help you?")
    states_co = rng.random() < 0.7
    T.say("C", f"Hi {agent}, this is {cust_name}" + (f" from {cust_co}." if states_co else ".") + " I'm calling about an invoice, there's a problem with it.")
    if rng.random() < 0.5:
        q, a = rng.choice(SMALL_TALK)
        T.say("A", q)
        T.say("C", a)
    if rng.random() < 0.6:
        T.say("A", "Before we start, can you confirm the registered phone number on the account?")
        T.say("C", "It's the office number, ends in the usual. You should see it there.")
        T.say("A", "Yes, that matches. Thank you.")
    T.say("A", f"Sure, let me pull it up. Today is {say_date(today, rng)}, I'll log the call against that. Could I have your customer ID first?")
    T.say("C", f"Yes, it's {cid}.")
    T.say("A", f"{say_digits(cid, rng)}. Got it. And the invoice number?")
    if rng.random() < 0.3:
        wrong = inv[1] + inv[0] + inv[2:] if inv[0] != inv[1] else str(int(inv) + 1)
        T.say("C", f"Invoice number is {wrong}.")
        T.say("A", f"{wrong}... hmm, that one isn't showing under your account. Could you check once?")
        T.say("C", f"Sorry, I swapped the digits. It's {inv}.")
    else:
        T.say("C", f"Invoice number is {inv}.")
    T.say("A", f"Yes, invoice {inv} dated {say_date(inv_date, rng)}, billed amount {say_amount(bill, rng)}. Is that the one?")
    T.say("C", f"That's the one. {COMPLAINTS[ctype]}")
    T.say("A", f"I'm sorry about that, {sir}. Which items?")

    n = rng.randint(2, 6)
    its = []
    for desc, _h, uom, _r, _g in rng.sample(ITEMS, n):
        q = rng.choice([1, 2, 4, 5, 6, 10, 12, 15, 20, 25, 30, 40, 50, 60, 100])
        its.append({"spoken": mangle_name(desc, rng), "q": q, "uom": uom.lower(), "withdrawn": False})
    for i, it in enumerate(its):
        unit = it["uom"] if it["uom"] not in ("nos", "pcs") else "piece"
        T.say("C", f"{'First' if i == 0 else rng.choice(['Then', 'Next', 'Also'])}, {say_qty(it['q'], rng)} {plural(unit, it['q'])} of {it['spoken']}.")
        if rng.random() < 0.5:
            T.say("A", rng.choice(["Noted. Next.", "Okay, got it.", f"{it['spoken'].capitalize()}, yes."]))
    if len(its) > 2 and rng.random() < 0.4:
        w = rng.choice(its)
        w["withdrawn"] = True
        if ctype == "Short delivery":
            T.say("A", f"One second, for the {w['spoken']} the system shows it was sent as a separate consignment. Did your store check?")
            T.say("C", f"Hang on... oh, okay, it came yesterday. Sorry, take the {w['spoken']} out of the complaint.")
        else:
            T.say("A", f"One second, the {w['spoken']} line looks correct on our side. Can you check once?")
            T.say("C", f"Let me see... yes, you're right, that one is fine. Take the {w['spoken']} out of the complaint.")
        T.say("A", "Done, I've dropped that from the complaint.")
    fin = [x for x in its if not x["withdrawn"]]
    filler(T, rng, rng.choice([1, 2, 2, 3]))
    if rng.random() < 0.45:
        T.say("A", "So the complaint covers: " + "; ".join(
            (f"{x['spoken']}, {x['q']}" if rng.random() < 0.5 else x["spoken"]) for x in fin) + ". Right?", clean=True)
        T.say("C", "Yes, that's right.")

    refund = mode = pct = None
    if rng.random() < 0.88:
        if rng.random() < 0.7:
            p = rng.choice([5, 10, 12.5, 15, 20, 25, 30, 40, 50, 100])
            refund = bill * p / 100
            refund = round(refund)
        else:
            refund = rng.randint(4, bill // 500) * 125
        pct = round(refund / bill * 100, 2)
        mode = rng.choice(MODES)
        T.say("C", rng.choice(["Honestly this is the second time this quarter. Our stores team is very upset, the site work got delayed because of this.",
                               "We had to explain this to our own client also. It's quite embarrassing for us, you know.",
                               "I've already sent two emails about this and nobody replied, that's why I'm calling."]))
        T.say("A", rng.choice(["I completely understand, and I apologise. I'll make sure this is escalated properly.",
                               "I'm really sorry for the trouble. Let me see what best I can do for you today."]))
        T.say("C", "I don't want a redelivery. Just adjust the money.")
        T.say("A", f"Okay, let me calculate. For those items it comes to {say_amount(int(refund), rng)}.")
        T.say("C", "Yes, that matches what we worked out.")
        T.say("A", f"The refund will be given as {mode.lower() if mode != 'UPI refund' else 'a UPI refund'}. Is that okay?")
        T.say("C", "That's fine.")
    else:
        T.say("C", "Please just send the replacement.")
        T.say("A", "Sure, we'll send a replacement at no cost.")
        mode = "Replacement"

    ticket = str(rng.randint(100000, 999999))
    T.say("A", f"I'm raising a ticket now. Your ticket number is {say_digits(ticket, rng)}.")
    T.say("C", f"{ticket}? Let me write it down. When will this be sorted?")
    first = today + dt.timedelta(days=rng.randint(5, 12))
    if rng.random() < 0.5:
        T.say("A", f"You should have it by {say_date(first, rng)}.")
        T.say("C", "Okay.")
        phrase, resolve = relative_delivery(today, rng)
        while resolve == first:
            phrase, resolve = relative_delivery(today, rng)
        T.say("A", f"Sorry, one second, approvals are slow this week. I said {say_date(first, rng)} earlier, but it will actually be {phrase}.")
        T.say("C", "A little longer, but fine.")
    else:
        phrase, resolve = relative_delivery(today, rng)
        T.say("A", f"It will be resolved {phrase if 'from today' in phrase else 'by ' + phrase}.")
        T.say("C", "Okay, thanks.")
    T.say("A", f"Thank you for calling {supplier}. Have a good day.")

    G = "analysis"
    fields = [
        Field(["items_in_complaint", "affected_item_count"], "Number of items the complaint covers (after any withdrawn).", "integer", len(fin), G, 2),
        Field(["units_affected"], "Sum of the quantities of the items the complaint covers.", "number", sum(x["q"] for x in fin), G, 2),
        Field(["refund_percent_of_bill", "refund_share"], "Agreed refund or credit as a percentage of the billed amount, rounded to 2 decimals.", "number", pct, G, 2),
        Field(["resolution_days", "days_until_resolution"], "Days from the call date to the promised resolution date.", "integer", (resolve - today).days, G, 2),
        Field(["invoice_age_days", "days_since_invoice"], "Days from the invoice date to the call date.", "integer", (today - inv_date).days, G, 2),
        Field(["complaint_type", "issue"], "What the complaint is about.", "string", ctype),
        Field(["billed_amount", "invoice_amount"], "Amount on the invoice in INR.", "number", bill),
        Field(["customer_id", "account_number"], "Customer ID, digits only.", "string", cid),
        Field(["refund_amount"], "Refund or credit agreed in INR.", "number", refund),
        Field(["resolution_date", "resolve_by"], "Date the agent finally promised it would be resolved by,", "date", resolve),
        Field(["invoice_number"], "Invoice number in question (after any correction), digits only.", "string", inv),
        Field(["ticket_number"], "Ticket number the agent gave, digits only.", "string", ticket),
        Field(["refund_mode"], "How the customer will be compensated.", "string", mode, None, 0.6),
        Field(["bill_date"], "Date of that invoice,", "date", inv_date),
        Field(["agent_name", "representative"], "First name of the supplier's agent.", "string", agent),
        Field(["date_of_call", "call_date"], "Date of the call,", "date", today),
        Field(["company"], "Customer's company name exactly as said.", "string", cust_co if states_co else None, "customer", 0.5),
        Field(["supplier"], "The supplier company that answered the call.", "string", supplier, None, 0.4),
    ]
    qi = (["quantity", "qty", "units"], "Quantity the complaint covers for this item", "number")
    arrays = [Field(["complaint_items", "affected_items", "items_in_complaint_list"],
                    "Items the complaint covers (withdrawn items excluded), in the order they were mentioned",
                    "array", [{"item": x["spoken"], "quantity": x["q"]} for x in fin],
                    items=[ITEM_NAME, qi] if rng.random() < 0.7 else [ITEM_NAME]),
              Field(["withdrawn_items", "items_removed_from_complaint"], "Items taken out of the complaint during the call",
                    "array", [{"item": x["spoken"]} for x in its if x["withdrawn"]], items=[ITEM_NAME]),
              participants_field(rng, a_lab, c_lab, agent, cust_name)]
    return T.render(), fields, arrays


QUESTIONS = ["What was finally agreed on this call? Use the schema.", "Extract the details agreed on this phone call.",
             "Listen to the call transcript and fill in the schema.", "Fill in the schema from this call transcript.",
             "Using the transcript, extract what was agreed in the requested JSON format.",
             "Read this call and return the requested fields."]


def generate(rng: random.Random) -> dict:
    if rng.random() < 0.55:
        ctx, fields, arrays = order_call(rng)
        layout = "order_call"
    else:
        ctx, fields, arrays = support_call(rng)
        layout = "support_call"
    must = None
    if rng.random() < 0.4:
        a = rng.choices(arrays, weights=[5, 2, 3])[0]
        fields = fields + [a]
        must = [a.names[0]]
    return build_record(fields, rng, context=ctx, question=rng.choice(QUESTIONS), source_category="call",
                        layout=layout, n_min=4, n_max=10, must=must)


if __name__ == "__main__":
    import json
    import sys

    r = generate(random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
    print(r["context"])
    print(r["question"])
    print(json.dumps(json.loads(r["json_schema"]), indent=1)[:3000])
    print(r["ground_truth"])
