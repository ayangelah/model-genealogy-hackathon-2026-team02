"""CPU checks for model selection, response boundaries and pilot gating."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.category_shadows import model_support as m
from experiments.category_shadows.continue_bases import reconcile

class Tokenizer:
    def encode(self,s,add_special_tokens=False): return list(s.encode())
    def apply_chat_template(self,messages,**kwargs):
        header='user:'+messages[0]['content']+'<|start|>assistant'
        return header if len(messages)==1 else header+'<|channel|>final<|message|>'+messages[1]['content']+'<|return|>'

class Database:
    def __init__(self,queue):self.queue=queue
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def execute(self,*args):return self.queue.tasks

class Queue:
    def __init__(self,tasks):self.tasks=tasks;self.submitted=[]
    def connect(self):return Database(self)
    def enqueue(self,repo,commit,script,config,runner,user):
        tid=str(len(self.submitted))
        self.submitted.append(config)
        self.tasks.append(dict(id=tid,config=json.dumps(config),status='queued',output_dir=None))
        return tid

class Tests(unittest.TestCase):
    def test_gpt_boundary(self):
        x,y=m.encode({'base':{'repo':'openai/gpt-oss-20b'}},Tokenizer(),'question','answer',3)
        self.assertTrue(bytes(x).decode().endswith('<|start|>assistant<|channel|>final<|message|>'))
        self.assertEqual(bytes(y),b'ans')
    def test_targets_exclude_vision_and_experts(self):
        config=dict(base=dict(repo='google/gemma-4-31B-it',multimodal=True),target_modules=['q_proj','k_proj','v_proj','o_proj'])
        self.assertTrue(m.attention_target('model.language_model.layers.0.self_attn.q_proj',config))
        self.assertFalse(m.attention_target('model.vision_tower.layers.0.self_attn.q_proj',config))
        config['base']=dict(repo='openai/gpt-oss-20b')
        self.assertTrue(m.attention_target('model.layers.0.self_attn.q_proj',config))
        self.assertFalse(m.attention_target('model.layers.0.mlp.q_proj',config))
    def test_pilot_gate_and_idempotent_reconciliation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'pilot';output.mkdir()
            training=dict(name='training',experiment_root=str(root))
            (root/'plans.json').write_text(json.dumps([dict(pilot=dict(name='pilot'),training=[training])]))
            pilot=dict(id='p',config=json.dumps(dict(name='pilot',experiment_root=str(root))),status='running',output_dir=str(output))
            q=Queue([pilot])
            self.assertFalse(reconcile(q,root,'commit'));self.assertFalse(q.submitted)
            pilot['status']='failed'
            self.assertTrue(reconcile(q,root,'commit'));self.assertFalse(q.submitted)
            pilot['status']='succeeded'
            (output/'result.json').write_text(json.dumps(dict(passed=True,activation_checkpointing=dict(backbone=False,head=False))))
            self.assertFalse(reconcile(q,root,'commit'));self.assertEqual(len(q.submitted),1)
            reconcile(q,root,'commit');self.assertEqual(len(q.submitted),1)
            self.assertEqual(q.submitted[0]['pilot_task_id'],'p')

if __name__=='__main__':unittest.main()
