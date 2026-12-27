from pathlib import Path
import json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import remote
for lang in ('fr','en'):
    paths = [remote.notebook(i,lang) for i in range(1,5)]
    paths += [remote.training_notebook(lang)]
    paths += [remote.evaluation_notebook(i,lang) for i in (5,6,7)]
    for path in paths:
        code = ''.join(json.loads(path.read_text(encoding='utf8'))['cells'][-1]['source'])
        compile(code,str(path),'exec')
    assert 'comparison/bitbots.py' in code and 'live_compare' in code
print('16 notebooks OK')
