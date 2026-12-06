import collections
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from build_probes import SPECS, prompt_for

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dataset_reference_nll'))
import generate
from common import digest, read_rows


class SurveyTests(unittest.TestCase):
    def test_fast_teacher_reaches_next_dataset_while_slow_teacher_waits(self):
        advanced = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'probes').mkdir();manifests=[]
            for name in ['a','b']:
                path=root/'probes'/(name+'.jsonl')
                path.write_text(''.join(json.dumps(dict(dataset=name,prompt=f'{name}:{i}',prompt_id=f'{name}:{i}',sample_index=i))+'\n' for i in range(50)))
                manifests.append(dict(dataset=name,prompts=50,sha256=digest(path.read_bytes())))
            (root/'probes/manifest.json').write_text(json.dumps(manifests))
            def post(url,*,headers,json,timeout):
                prompt=json['messages'][0]['content']
                if json['model']=='fast' and prompt=='b:0': advanced.set()
                if json['model']=='slow' and prompt=='a:0':
                    if not advanced.wait(3): raise RuntimeError('Fast teacher was blocked')
                raw=dict(id=json['model']+prompt,choices=[dict(message=dict(content='answer'),finish_reason='stop')],usage=dict(cost=0.01))
                return SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:raw)
            with (
                patch.object(generate,'TEACHERS',{'fast':'fast','slow':'slow'}),
                patch.object(generate,'worker_counts',return_value={'fast':1,'slow':1}),
                patch.object(generate.TeacherLimiter,'wait',return_value=True),
                patch.object(generate.signal,'signal'),
                patch.dict(generate.os.environ,OPENROUTER_API_KEY='test'),
                patch.object(generate.requests,'Session',return_value=SimpleNamespace(post=post)),
                patch.object(generate.requests,'get',return_value=SimpleNamespace(raise_for_status=lambda:None,json=lambda:dict(data=[dict(id=m,pricing=dict(prompt='0',completion='0')) for m in ['fast','slow']]))),
                patch('builtins.print'),
            ):
                self.assertTrue(generate.generate(root,9,datasets={'a':'math','b':'math'},limit=50,dataset_order=['a','b']))
                self.assertTrue(advanced.is_set())
                self.assertFalse((root/'generation/failures.jsonl').exists())

    def test_catalog_and_answers(self):
        self.assertEqual(collections.Counter(s[1] for s in SPECS), {'reasoning':16,'math':16,'IF':16})
        self.assertEqual(len({s[0] for s in SPECS}),48)
        self.assertNotIn('SECRET',prompt_for('mathqa',dict(Problem='q',options='a,b',Rationale='SECRET',correct='SECRET')))
        self.assertEqual(prompt_for('complexbench',dict(instruction_en='task',scoring_questions='SECRET')),'task')
        self.assertEqual(prompt_for('clutrr',dict(story='story',query='How is A related to B?',label='SECRET')),'story\n\nHow is A related to B?')
        with self.assertRaises(ValueError):
            prompt_for('messages',dict(tools=[{}],messages=[]))

    def test_subset_dynamic_workers_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'probes').mkdir(); manifests=[]
            for name in ['a','b']:
                path=root/'probes'/(name+'.jsonl')
                path.write_text(''.join(json.dumps(dict(dataset=name,prompt=f'{name}:{i}',prompt_id=f'{name}:{i}',sample_index=i))+'\n' for i in range(50)))
                manifests.append(dict(dataset=name,prompts=50,sha256=digest(path.read_bytes())))
            (root/'probes/manifest.json').write_text(json.dumps(manifests))
            def post(url,*,headers,json,timeout):
                raw=dict(id=json['model']+json['messages'][0]['content'],choices=[dict(message=dict(reasoning='why',content='answer'),finish_reason='stop')],usage=dict(cost=0.01))
                return SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:raw)
            with (
                patch.object(generate,'TEACHERS',{'one':'model1','two':'model2'}),
                patch.object(generate,'worker_counts',return_value={'one':5,'two':4}),
                patch.object(generate.TeacherLimiter,'wait',return_value=True),
                patch.object(generate.signal,'signal'),
                patch.dict(generate.os.environ,OPENROUTER_API_KEY='test'),
                patch.object(generate.requests,'Session',return_value=SimpleNamespace(post=post)),
                patch.object(generate.requests,'get',return_value=SimpleNamespace(raise_for_status=lambda:None,json=lambda:dict(data=[dict(id=m,pricing=dict(prompt='0',completion='0')) for m in ['model1','model2']]))),
                patch('builtins.print'),
            ):
                for name in ['a','b']:
                    self.assertTrue(generate.generate(root,9,datasets={name:'math'},limit=50,balanced=True,allow_subset=True,dynamic_workers=True))
                    rows=read_rows(root/'generation/responses.jsonl')
                    self.assertEqual(sum(r['dataset']==name for r in rows),100)
                    self.assertTrue((root/f'completed/{name}-50.json').exists())
                self.assertEqual(len({(r['teacher'],r['prompt_id']) for r in rows}),200)
                self.assertTrue(generate.generate(root,9,datasets={'a':'math'},limit=50,allow_subset=True,dynamic_workers=True))
                self.assertEqual(len(read_rows(root/'generation/responses.jsonl')),200)


if __name__=='__main__':unittest.main()
