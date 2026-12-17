import sys, modal
for cid in sys.argv[1:]:
    fc = modal.FunctionCall.from_id(cid)
    try:
        r = fc.get(timeout=0)
        print(cid[-6:], "DONE", (str(r)[:80] if not isinstance(r, dict) else r.get("model_id")))
    except TimeoutError:
        print(cid[-6:], "running")
    except Exception as e:
        print(cid[-6:], "FAILED", repr(e)[:200])
