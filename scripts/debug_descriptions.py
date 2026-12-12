import json, re
from pathlib import Path
p=Path('phase_7_evaluate.ipynb')
raw=json.loads(p.read_text(encoding='utf-8'))
found=False
for cell in raw.get('cells',[]):
    if cell.get('cell_type')!='code':
        continue
    source='\n'.join(cell.get('source',[]))
    m=re.search(r'descriptions\s*=\s*"""(.*?)"""', source, flags=re.S)
    if m:
        block=m.group(1)
        lines=[line.strip() for line in block.splitlines() if line.strip()]
        print('FOUND', len(lines))
        for i,l in enumerate(lines[:10],1):
            print(i, l)
        found=True
        break
if not found:
    print('NOT FOUND')
