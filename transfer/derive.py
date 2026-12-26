"""Fetch U.S. daily PRCP observations and derive an out-of-region scheduling replay."""
from pathlib import Path
import csv, hashlib, json, calendar, datetime, sys, urllib.request
ROOT=Path(__file__).resolve().parent
STATIONS=['USW00014739', 'USW00013874', 'USW00024229', 'USW00012960']
BASE='https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/'
def sha(a): return hashlib.sha256(a).hexdigest()

def derive():
    obs=[]
    meta={}
    for sta in STATIONS:
        filename=sta+'.dly'
        p=ROOT/filename
        data=p.read_bytes() if p.exists() else urllib.request.urlopen(BASE+filename,timeout=90).read()
        meta[sta]=dict(url=BASE+filename,raw_sha256=sha(data))
        d={}
        for line in data.decode('ascii').splitlines():
            if line[17:21]!='PRCP':continue
            assert len(line)==269 and line[:11]==sta
            year,month=int(line[11:15]),int(line[15:17])
            if not 1960<=year<=2024:continue
            for day in range(1,calendar.monthrange(year,month)[1]+1):
                rec=line[21+8*(day-1):21+8*day]
                val=int(rec[:5])
                if val>=0 and rec[6]==' ':
                    key=datetime.date(year,month,day)
                    assert key not in d
                    d[key]=val
        assert d
        obs.append(d)
    rows=[]
    for y in range(1960,2025):
        for t in range(0,364+2*calendar.isleap(y),2):
            a=datetime.date(y,1,1)+datetime.timedelta(days=t)
            b=a+datetime.timedelta(days=1)
            if not all(a in d and b in d for d in obs): continue
            rows.append([a.isoformat(),b.isoformat()]+[d[day] for d in obs for day in (a,b)])
    from io import StringIO
    s=StringIO(); w=csv.writer(s,lineterminator='\n')
    w.writerow(['first','second']+[f'{sta}_day{i}' for sta in STATIONS for i in (1,2)])
    w.writerows(rows)
    output=s.getvalue().encode()
    dest=ROOT/'pairs.csv'
    if dest.exists() and sha(dest.read_text().replace('\r\n','\n').encode())!=sha(output) and '--replace' not in sys.argv:
        raise ValueError('Current upstream observations differ from fixed release. Use --replace only in a separate copy.')
    dest.write_bytes(output)
    print('Derived data SHA256',sha(output))
    manifest=dict(data_sha256=sha(output),source='NOAA GHCN-Daily U.S. subset, daily PRCP, tenths of a millimeter',doi='https://doi.org/10.7289/V5D21VHZ',stations=meta,
       total=len(rows),calibration=sum(int(r[0][:4])<=1994 for r in rows),test=sum(int(r[0][:4])>1994 for r in rows))
    if not (ROOT/'sources.json').exists() or '--replace' in sys.argv:
        (ROOT/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)
if __name__=='__main__': derive()
