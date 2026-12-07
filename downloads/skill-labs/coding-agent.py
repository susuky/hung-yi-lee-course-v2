"""Run: python coding-agent.py. Repair quote(); failing cases are the exercise.
Contract: all prices/amounts are integer cents; quantities >= 0. Sum first.
Discount amount = subtotal // 10 when PRE-DISCOUNT subtotal >= 10000 cents.
Shipping is free at that threshold; otherwise 500 cents. Empty cart costs 0.
Negative quantities/prices raise ValueError. Do not modify CASES to hide failures.
"""
import json
CASES=[
    ("empty",[],0),("small",[(1000,2)],2500),
    ("threshold",[(5000,2)],9000),("above",[(10001,1)],9001),
    ("zero_quantity",[(800,0)],0),("rounding",[(10009,1)],9009),
    ("mixed",[(3000,2),(2000,2)],9000),
    ("negative_quantity",[(1000,-1)],"ValueError"),
    ("negative_price",[(-1000,1)],"ValueError")]
def quote(cart):
    # Deliberately incomplete starting implementation: use the contract above.
    subtotal=sum(price*quantity for price,quantity in cart)
    if subtotal>10000:subtotal=int(subtotal*0.9)
    return subtotal+(500 if subtotal<10000 else 0)
def run():
    results=[]
    for name,cart,expected in CASES:
        try:actual=quote(cart)
        except Exception as error:actual=type(error).__name__
        results.append({"case":name,"expected":expected,"actual":actual,"pass":actual==expected})
    return {"passed":sum(row["pass"] for row in results),"total":len(results),"cases":results}
if __name__=="__main__":print(json.dumps(run(),indent=2))
