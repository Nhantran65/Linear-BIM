"""Extract a versioned Finland Publication Forum shortlist from the CSC archive."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from urllib.request import urlopen
import json,sys,hashlib

url='https://jufo-rest.csc.fi/v1.1/massa.json.zip'
data=Path(sys.argv[1]).read_bytes() if len(sys.argv)>1 else urlopen(url,timeout=90).read()
channels=['53610','61154','67178','57521','80153','61638','59924','67181']
with ZipFile(BytesIO(data)) as z:
    item=next(i for i in z.infolist() if i.filename.endswith('massa.json'))
    rows={r['Jufo_ID']:r for r in json.loads(z.read(item)) if r['Jufo_ID'] in channels}
out=dict(source=url,archive_date=list(item.date_time[:3]),sha256=hashlib.sha256(data).hexdigest(),channels=[])
for channel in channels:
    r=rows[channel]
    out['channels'].append({k:r[k] for k in ['Jufo_ID','Name','ISSNL','Active','Level','newLevel','Jufo_history']})
    print(r['Name'],r['Level'],r['Jufo_history'][-16:])
Path(__file__).with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
