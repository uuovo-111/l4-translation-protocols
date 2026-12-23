import unittest,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from experiment import majority,evaluate,items,resource
class ProtocolTests(unittest.TestCase):
 def test_vote_and_tie(self):
  self.assertEqual(majority([{'x':'甲。'},{'x':'甲'},{'x':'乙'}],'x'),'甲。')
  self.assertEqual(majority([{'x':'甲'},{'x':'乙'},{'x':'丙'}],'x'),'甲')
 def test_incomplete_response_rejected(self):
  with self.assertRaises(ValueError):items({'items':[{'id':'A','translation':'甲'}]},['A','B'])
 def test_missing_unit_fails(self):
  case={'evaluation':{'required':['三十','分钟','过期']}}
  self.assertFalse(evaluate('三十后过期',case)['passed'])
  self.assertTrue(evaluate('三十分钟后过期',case)['passed'])
 def test_accounting(self):
  self.assertEqual(resource([{'elapsedSeconds':1,'usage':{'prompt_tokens':7,'completion_tokens':3}}])['promptTokens'],7)
 def test_saved_protocol_pairing(self):
  rows=json.loads((ROOT/'evidence/results.json').read_text());self.assertEqual(len(rows),144)
  for split,n in [('dev',8),('test',16)]:
   sets=[{r['id'] for r in rows if r['split']==split and r['protocol']==p} for p in ['direct','decomposed','majority','verified']]
   self.assertTrue(all(s==sets[0] and len(s)==n for s in sets))
 def test_prompts_exclude_private_labels(self):
  for path in (ROOT/'evidence/raw').glob('*.json'):
   prompt=json.loads(path.read_text())['prompt']
   self.assertNotIn('"evaluation"',prompt);self.assertNotIn('"reference"',prompt)
if __name__=='__main__':unittest.main()
