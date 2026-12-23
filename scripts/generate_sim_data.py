import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from recova import db
from recova.pipeline import process_failed_payment


def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=100); ap.add_argument('--seed',type=int,default=0); a=ap.parse_args(); rng=random.Random(a.seed); db.init_db()
 codes=['insufficient_funds','issuer_unavailable','network_error','do_not_honor','card_expired','card_lost']
 for i in range(a.n):
  code=rng.choice(codes); eid=f'sim_{a.seed}_{i}'; data={'event_id':eid,'payment_id':f'pay_{i}','subscription_id':f'sub_{i}','customer_id':f'cust_{i}','amount':rng.randint(10000,200000),'currency':'INR','status':'failed','error_code':code,'error_reason':code,'raw_payload':json.dumps({'seed':a.seed,'i':i})}
  db.insert_payment_event(data)
  with db.get_connection() as c: row=c.execute('select id from payment_events where event_id=?',(eid,)).fetchone()
  process_failed_payment(row['id'])
 print(f'Generated and processed {a.n} events (seed={a.seed})')
if __name__=='__main__': main()
