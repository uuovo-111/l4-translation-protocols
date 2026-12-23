"""Compare protocols without exposing evaluation labels to generation or selection."""
import argparse,json,re,time,collections,hashlib
from pathlib import Path
from model import ModelClient,load_env
ROOT=Path(__file__).resolve().parents[1]
def items(response,ids):
 rows=response['items'];out={r['id']:r['translation'] for r in rows}
 if len(rows)!=len(ids) or set(out)!=set(ids) or any(not isinstance(x,str) for x in out.values()):raise ValueError('Invalid or incomplete batch')
 return out
def normalize(s):return re.sub(r'[\W_]+','',s)
def majority(pool,key):
 votes=collections.Counter(normalize(p[key]) for p in pool)
 best=max(votes.values());return next(p[key] for p in pool if votes[normalize(p[key])]==best)
def evaluate(text,case):
 missing=[w for w in case['evaluation']['required'] if w not in text]
 return {'passed':not missing,'missingRequiredMarkers':missing}
def resource(calls):
 return {'calls':len(calls),'seconds':sum(c['elapsedSeconds'] for c in calls),'promptTokens':sum(c['usage'].get('prompt_tokens',0) for c in calls),'completionTokens':sum(c['usage'].get('completion_tokens',0) for c in calls)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--env-file');ap.add_argument('--split',choices=['dev','test','all'],default='all');args=ap.parse_args();load_env(args.env_file)
 client=ModelClient(ROOT/'evidence/raw');cases=json.loads((ROOT/'data/tasks.json').read_text());materials=json.loads((ROOT/'data/materials.json').read_text());results=[];accounting={}
 for split in ['dev','test']:
  batch=[c for c in cases if c['split']==split]
  if args.split!='all' and args.split!=split:continue
  ids=[c['id'] for c in batch];public=[{'id':c['id'],'source':c['source']} for c in batch]
  common='Translate these policy sentences faithfully into Chinese. Preserve negation, conditions, modality, quantities, temporal order and exceptions. Return {"items":[{"id":"...","translation":"..."}]}. Sentences: '+json.dumps(public,ensure_ascii=False)
  protocols={};calls={}
  start=len(client.calls);protocols['direct']=items(client.call(split+'-direct',common),ids);calls['direct']=client.calls[start:]
  start=len(client.calls);analysis=client.call(split+'-constraints','Extract concise observable translation constraints (not a reasoning trace) for each sentence as {"constraints":[{"id":"...","constraints":["..."]}]}. Sentences: '+json.dumps(public))
  protocols['decomposed']=items(client.call(split+'-decomposed',common+'\nChecked constraints: '+json.dumps(analysis,ensure_ascii=False)),ids);calls['decomposed']=client.calls[start:]
  start=len(client.calls);pool=[items(client.call(split+f'-candidate-{i}',common,0.7),ids) for i in range(3)];pool_calls=client.calls[start:]
  protocols['majority']={key:majority(pool,key) for key in ids};calls['majority']=pool_calls
  start=len(client.calls);selection=client.call(split+'-verifier','Choose the most faithful Chinese translation for each source, checking negation, quantities, exceptions and modality. You have no reference translations. Return {"choices":[{"id":"...","index":0,"reason":"brief observable violation or strength"}]}; index must be 0,1,2. '+json.dumps([{'id':c['id'],'source':c['source'],'candidates':[p[c['id']] for p in pool]} for c in batch],ensure_ascii=False))
  choices={r['id']:r for r in selection['choices']}
  if set(choices)!=set(ids) or any(type(r['index']) is not int or r['index'] not in range(3) for r in choices.values()):raise ValueError('Invalid selection')
  protocols['verified']={key:pool[choices[key]['index']][key] for key in ids};calls['verified']=pool_calls+client.calls[start:]
  fixed={c['id']:c['glossary'] for c in batch};retrieved={c['id']:{d['term']:d['translation'] for d in materials if d['term'].lower() in c['source'].lower()} for c in batch}
  for name,docs in [('fixed-material',fixed),('retrieved-material',retrieved)]:
   start=len(client.calls);protocols[name]=items(client.call(split+'-'+name,common+'\nAuthoritative glossary (use where applicable): '+json.dumps(docs,ensure_ascii=False)),ids);calls[name]=client.calls[start:]
  (ROOT/'evidence'/f'{split}-candidate-pool.json').write_text(json.dumps({'pool':pool,'choices':choices,'fixed':fixed,'retrieved':retrieved},ensure_ascii=False,indent=2))
  for name,out in protocols.items():
   accounting[split+'/'+name]=resource(calls[name])
   for c in batch:results.append({'split':split,'protocol':name,'id':c['id'],'translation':out[c['id']],**evaluate(out[c['id']],c),'poolCoverage':any(evaluate(p[c['id']],c)['passed'] for p in pool) if name in ['majority','verified'] else None})
 summary=[]
 for key,cost in accounting.items():
  split,protocol=key.split('/');rows=[r for r in results if r['split']==split and r['protocol']==protocol];summary.append({'split':split,'protocol':protocol,'n':len(rows),'passed':sum(r['passed'] for r in rows),**cost})
 (ROOT/'evidence/results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n');(ROOT/'evidence/summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
 (ROOT/'evidence/billing.json').write_text(json.dumps({'actualCalls':resource(client.calls),'note':'Protocol costs include their full candidate generation. Candidate pool is shared once in actual billing; protocol totals must not be summed as billed cost.'},indent=2)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
