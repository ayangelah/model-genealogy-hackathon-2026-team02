"""Freeze 48 additional non-agentic candidates for a 64-dataset, 50-row survey."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# name, category, source, config, split, prompt adapter
SPECS = [
('commonsenseqa','reasoning','tau/commonsense_qa','default','train','choices'),
('openbookqa','reasoning','allenai/openbookqa','main','train','choices'),
('boolq','reasoning','google/boolq','default','train','boolq'),
('winogrande','reasoning','allenai/winogrande','winogrande_debiased','train','winogrande'),
('hellaswag','reasoning','Rowan/hellaswag','default','train','hellaswag'),
('logiqa','reasoning','fireworks-ai/logiqa','default','train','logiqa'),
('proofwriter','reasoning','tasksource/proofwriter','default','train','proofwriter'),
('ruletaker','reasoning','tasksource/ruletaker','default','train','ruletaker'),
('qasc','reasoning','allenai/qasc','default','train','choices'),
('quartz','reasoning','allenai/quartz','default','train','quartz'),
('sciq','reasoning','allenai/sciq','default','train','sciq'),
('clutrr','reasoning','tasksource/clutrr','default','train','clutrr'),
('copa','reasoning','aps/super_glue','copa','train','copa'),
('rte','reasoning','aps/super_glue','rte','train','rte'),
('wic','reasoning','aps/super_glue','wic','train','wic'),
('wsc','reasoning','aps/super_glue','wsc.fixed','train','wsc'),
('aqua','math','deepmind/aqua_rat','raw','train','aqua'),
('asdiv','math','EleutherAI/asdiv','asdiv','validation','asdiv'),
('calc_mawps','math','MU-NLPC/Calc-mawps','default','train','question'),
('multiarith','math','ChilleD/MultiArith','default','train','question'),
('mathinstruct','math','TIGER-Lab/MathInstruct','default','train','instruction'),
('orca_math','math','microsoft/orca-math-word-problems-200k','default','train','question'),
('gsm_symbolic','math','apple/GSM-Symbolic','main','test','question'),
('math_plus','math','TIGER-Lab/MATH-plus','train','train','instruction'),
('deepmath','math','zwhe99/DeepMath-103K','default','train','question'),
('openr1_math','math','open-r1/OpenR1-Math-220k','default','train','problem'),
('tulu_math','math','allenai/tulu-3-sft-personas-math','default','train','prompt'),
('mathqa','math','regisss/math_qa','default','train','mathqa'),
('numina','math','project-numina/NuminaMath-CoT','default','train','problem'),
('tabmwp','math','tasksource/tabmwp','default','train','tabmwp'),
('finqa','math','ChanceFocus/flare-finqa','default','train','finqa'),
('tatqa','math','next-tat/TAT-QA','default','train','tatqa'),
('infobench','IF','kqsong/InFoBench','default','train','infobench'),
('multi_if','IF','facebook/Multi-IF','default','train','multi_if'),
('cfbench','IF','nvidia/Nemotron-RL-CFBench-v1','default','train','messages'),
('collie','IF','anath2/collie','default','test','prompt'),
('structeval','IF','TIGER-Lab/StructEval','default','test','structeval'),
('if_multi_constraints','IF','allenai/IF_multi_constraints_upto5','default','train','messages'),
('livebench_if','IF','livebench/instruction_following','default','test','turns'),
('nemotron_if','IF','nvidia/Nemotron-Instruction-Following-Chat-v1','default','chat_if','messages'),
('alpaca','IF','tatsu-lab/alpaca','default','train','infobench'),
('dolly','IF','databricks/databricks-dolly-15k','default','train','dolly'),
('ultrachat','IF','HuggingFaceH4/ultrachat_200k','default','train_sft','prompt'),
('no_robots','IF','HuggingFaceH4/no_robots','default','train','prompt'),
('ifbench_multi','IF','allenai/IFBench_multi-turn','ifbench_constraints','test','ifbench_multi'),
('followbench','IF','YuxinJiang/FollowBench','English','data_en','followbench'),
('complexbench','IF','github:thu-coai/ComplexBench','English','data/data_final.json','complexbench'),
('sysbench','IF','PKU-Baichuan-MLSystemLab/SysBench','default','test','sysbench'),
]


def choices(question, options):
    if isinstance(options, dict):
        labels = options.get('label', list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')[:len(options['text'])])
        options = [f'{a}. {b}' for a,b in zip(labels, options['text'])]
    else:
        options = [f'{i+1}. {v}' for i,v in enumerate(options)]
    return question + '\n\n' + '\n'.join(options)


def messages_prompt(messages, keep_history=False):
    if isinstance(messages, str): messages=json.loads(messages)
    if keep_history:
        last = max(i for i,m in enumerate(messages) if m['role']=='user')
        messages=messages[:last+1]
    else:
        prefix=[]
        for m in messages:
            if m['role']=='assistant': break
            prefix.append(m)
        messages=prefix
    assert any(m['role']=='user' for m in messages)
    return '\n\n'.join(m['role'].upper()+': '+m['content'] for m in messages)


def prompt_for(adapter, r):
    if adapter in ('question','instruction','prompt','problem'): return r[adapter]
    if adapter=='choices': return choices(r.get('question',r.get('question_stem')), r['choices'])
    if adapter=='quartz': return r['para']+'\n\n'+choices(r['question'],r['choices'])
    if adapter=='boolq': return r['passage']+'\n\n'+r['question']+'\nAnswer yes or no.'
    if adapter=='winogrande': return choices('Fill the blank: '+r['sentence'],[r['option1'],r['option2']])
    if adapter=='hellaswag': return choices('Choose the most plausible continuation:\n'+r['ctx'],r['endings'])
    if adapter=='logiqa': return choices(r['context']+'\n\n'+r['question'],r['options'])
    if adapter=='proofwriter': return r['theory']+'\n\n'+r['question']+'\nAnswer True, False, or Unknown from the theory.'
    if adapter=='ruletaker': return r['context']+'\n\n'+r['question']+'\nIs the statement entailed by the context?'
    if adapter=='sciq':
        # All answer choices are input; sort by content hash to hide the gold position.
        options=sorted([r['correct_answer'],r['distractor1'],r['distractor2'],r['distractor3']],key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        return choices(r['question'],options)
    if adapter=='clutrr': return r['story']+'\n\n'+r['query']
    if adapter=='copa': return choices(r['premise']+'\nWhat is the most plausible '+r['question']+'?',[r['choice1'],r['choice2']])
    if adapter=='rte': return 'Premise: '+r['premise']+'\nHypothesis: '+r['hypothesis']+'\nDoes the premise entail the hypothesis?'
    if adapter=='wic': return r['sentence1']+'\n'+r['sentence2']+'\nDoes the word '+r['word']+' have the same meaning in both sentences?'
    if adapter=='wsc': return r['text']+'\nDoes '+r['span2_text']+' refer to '+r['span1_text']+'?'
    if adapter=='aqua': return choices(r['question'],r['options'])
    if adapter=='asdiv': return r['body']+'\n'+r['question']
    if adapter=='mathqa': return r['Problem']+'\n\n'+r['options']
    if adapter=='tabmwp': return choices(r['inputs'],r['choices_list']) if r['choices_list'] else r['inputs']
    if adapter=='finqa': return r['query']
    if adapter=='tatqa':
        questions=[q for q in r['questions'] if q['answer_type']=='arithmetic']
        if not questions: raise ValueError('No arithmetic question in table')
        return '\n'.join(' | '.join(row) for row in r['table']['table'])+'\n\n'+'\n'.join(p['text'] for p in r['paragraphs'])+'\n\n'+questions[0]['question']
    if adapter=='infobench': return r['instruction']+ ('\n\n'+r['input'] if r.get('input') else '')
    if adapter=='multi_if': return json.loads(r['turn_1_prompt'])['content']
    if adapter=='messages':
        if r.get('tools'): raise ValueError('Tool-dependent instruction excluded')
        return messages_prompt(r['messages'] or r['responses_create_params']['input'])
    if adapter=='structeval':
        if r['input_type']!='Text': raise ValueError('Non-text input excluded')
        return r['query']
    if adapter=='turns': return r['turns'][0]
    if adapter=='dolly': return r['instruction']+ ('\n\n'+r['context'] if r.get('context') else '')
    if adapter=='ifbench_multi': return messages_prompt(r['messages'],keep_history=True)
    if adapter=='followbench': return r['instruction']
    if adapter=='complexbench': return r['instruction_en']
    if adapter=='sysbench': return messages_prompt(r['messages'],keep_history=True)
    raise ValueError(adapter)


def build(spec, output, cache):
    name,cat,ds,config,split,adapter=spec
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=8,backoff_factor=2,status_forcelist=[429,500,502,503,504],respect_retry_after_header=True)))
    def get(url, **kw):
        r=session.get(url,timeout=90,**kw);r.raise_for_status();return r.json()
    frozen=cache/(name+'.json')
    if frozen.exists():
        snapshot=json.loads(frozen.read_text())
    elif ds.startswith('github:'):
        repo=ds.removeprefix('github:'); meta=get('https://api.github.com/repos/'+repo+'/commits/main'); rev=meta['sha']
        rows=get(f'https://raw.githubusercontent.com/{repo}/{rev}/{split}')
        snapshot=dict(revision=rev,rows=[dict(source_row=i,row=r) for i,r in enumerate(rows)])
        frozen.write_text(json.dumps(snapshot))
    else:
        meta=get('https://huggingface.co/api/datasets/'+ds);rev=meta['sha'];rows=[]
        if adapter=='followbench':
            for fn in sorted(x['rfilename'] for x in meta['siblings'] if x['rfilename'].startswith('data_en/') and x['rfilename'].endswith('.json')):
                rows.extend(dict(source_row=i,source_file=fn,row=r) for i,r in enumerate(get(f'https://huggingface.co/datasets/{ds}/resolve/{rev}/{fn}')))
                if len(rows)>=200: break
        elif adapter=='sysbench':
            data=get(f'https://huggingface.co/datasets/{ds}/resolve/{rev}/system_benchmark_eval_datas.json')
            rows=[dict(source_row=i,row=r) for i,r in enumerate(data['test'])]
        else:
            j=get('https://datasets-server.huggingface.co/rows',params=dict(dataset=ds,config=config,split=split,offset=0,length=100))
            assert not any(x.get('truncated_cells') for x in j['rows'])
            rows=[dict(source_row=x['row_idx'],row=x['row']) for x in j['rows']]
        assert get('https://huggingface.co/api/datasets/'+ds)['sha']==rev
        snapshot=dict(revision=rev,rows=rows);frozen.write_text(json.dumps(snapshot))
    selected=[]; rejected=[]
    for item in snapshot['rows']:
        try:
            prompt=prompt_for(adapter,item['row'])
            if not isinstance(prompt,str) or not prompt.strip(): raise ValueError('Empty prompt')
            if len(prompt.encode())>48000: raise ValueError('Prompt exceeds 48000 bytes')
        except (ValueError,KeyError,TypeError,AssertionError) as e:
            rejected.append(dict(source_row=item['source_row'],reason=str(e)));continue
        if cat in ('reasoning','math'): prompt+='\n\nExplain your reasoning and give the final answer.'
        index=len(selected);sha=hashlib.sha256(prompt.encode()).hexdigest()
        selected.append(dict(dataset=name,category=cat,source_dataset=ds,source_revision=snapshot['revision'],source_config=config,source_split=split,source_row=item['source_row'],source_file=item.get('source_file'),sample_index=index,prompt=prompt,prompt_id=f'{name}:{index:03d}:{sha}'))
        if len(selected)==50:break
    if len(selected)!=50:
        raise RuntimeError(f'{name}: only {len(selected)} usable prompts; rejected={rejected[:3]}')
    payload=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected).encode();(output/(name+'.jsonl')).write_bytes(payload)
    result=dict(dataset=name,category=cat,source_dataset=ds,source_config=config,source_split=split,source_revision=snapshot['revision'],prompts=50,sha256=hashlib.sha256(payload).hexdigest(),source_rows=[x['source_row'] for x in selected],rejected_rows=rejected,selection='First 50 usable text prompts in source order; no answer-based filtering',mean_prompt_bytes=sum(len(x['prompt'].encode()) for x in selected)/50)
    print(json.dumps(dict(dataset=name,status='ready',rejected=len(rejected))),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.cache.mkdir(parents=True,exist_ok=True)
    def safe(spec):
        try:return build(spec,a.output,a.cache)
        except Exception as e:
            print(json.dumps(dict(dataset=spec[0],error=str(e))),flush=True);return dict(dataset=spec[0],error=str(e))
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(safe,SPECS))
    (a.output/'build_results.json').write_text(json.dumps(results,indent=2))
    if any('error' in r for r in results):raise SystemExit(2)
    (a.output/'manifest.json').write_text(json.dumps(results,indent=2)+'\n')
