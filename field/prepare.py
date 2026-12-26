"""Build the released sufficient statistics for the public four-station benchmark.

Song Chen, Beijing Multi-Site Air Quality, UCI Machine Learning Repository
(2017), DOI 10.24432/C5RK5G. CC BY 4.0. See README.md for transformations.
The raw archive is hash checked and read in memory, never extracted.
"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timedelta
from collections import Counter
import csv
import io
import sys
import zipfile
import numpy as np

BASE = Path(__file__).resolve().parent
URL = 'https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip'
HASH = 'b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4'
GROUPS = {
    'A': ('Aotizhongxin', 'Changping', 'Dongsi', 'Huairou'),
    'B': ('Guanyuan', 'Dingling', 'Nongzhanguan', 'Shunyi'),
    'C': ('Wanliu', 'Gucheng', 'Tiantan', 'Wanshouxigong'),
}
START = datetime(2013,3,1)
END = datetime(2017,3,1)
HOURS = int((END-START).total_seconds()/3600)
NTRAIN = int((datetime(2015,3,1)-START).total_seconds()/3600)


def load_archive(path):
    if path:
        raw = Path(path).read_bytes()
    else:
        import requests
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        raw = r.content
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("UCI archive changed. Recheck version before using.")
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        inner = outer.read('PRSA2017_Data_20130301-20170228.zip')
    times = [(x.year,x.month,x.day,x.hour) for x in
             (START+timedelta(hours=i) for i in range(HOURS))]
    sites = {}
    with zipfile.ZipFile(io.BytesIO(inner)) as z:
        for member in sorted(n for n in z.namelist() if n.endswith('.csv')):
            station = Path(member).name.split('_')[2]
            data = np.empty((HOURS,2))
            with io.TextIOWrapper(z.open(member),encoding='utf-8-sig') as stream:
                for i,row in enumerate(csv.DictReader(stream)):
                    assert tuple(int(row[t]) for t in ['year','month','day','hour']) == times[i]
                    assert row['station'] == station
                    data[i,:] = [float(row[key]) if row[key]!='NA' else np.nan
                                 for key in ['PM2.5','WSPM']]
                assert i+1 == HOURS
            sites[station] = data
    assert len(sites) == 12 and set(sites)==set(sum(GROUPS.values(),()))
    return sites


def write(name, header, rows):
    with open(BASE/name, 'w', encoding='utf-8', newline='') as stream:
        f = csv.writer(stream,lineterminator='\n')
        f.writerow(header)
        f.writerows(rows)


def main():
    sites = load_archive(sys.argv[1] if len(sys.argv)>1 else None)
    table = Counter()
    coverage = Counter()
    meta = []
    for group,names in GROUPS.items():
        data = np.stack([sites[n] for n in names],axis=1)
        cut = np.nanquantile(data[:NTRAIN:2,:,0],.75,axis=0,method='linear')
        for i,n in enumerate(names):
            meta.append((group,i,n,cut[i],int(np.isfinite(data[:NTRAIN:2,i,0]).sum())))
        for k in range(0,HOURS,2):
            month = (START+timedelta(hours=k)).strftime('%Y-%m')
            pm,v,vnext = data[k,:,0],data[k,:,1],data[k+1,:,1]
            if not all(np.isfinite(t).all() for t in [pm,v,vnext]):
                coverage[group,month,'dropped']+=1
                continue
            # Rotate the tie order by nonoverlapping pair index, same order at t and t+1.
            order = (np.arange(4)+k//2)%4
            g = int(order[np.argmax(v[order])])
            j = int(order[np.argmax(vnext[order])])
            x = int((pm>cut) @ (1 << np.arange(4)))
            table[group,month,x,g,j] += 1
            coverage[group,month,'observed'] += 1
            coverage[group,month,'tie_g'] += int((v==v.max()).sum()>1)
            coverage[group,month,'tie_j'] += int((vnext==vnext.max()).sum()>1)
    write('sites.csv',['group','index','station','training_cut','n_valid_fit_pm25'],meta)
    write('panel.csv',['group','month','flags','forecast','priority','count'],
          [(*key,n) for key,n in sorted(table.items())])
    write('coverage.csv',['group','month','observed','dropped','tie_g','tie_j'],
          [(group,month,*(coverage[group,month,c] for c in
             ['observed','dropped','tie_g','tie_j']))
           for group,month in sorted(set(k[:2] for k in coverage))])
    assert sum(n for key,n in coverage.items() if key[-1] in ('observed','dropped')) == 3*HOURS//2
    print('Kept',sum(table.values()),'of',3*HOURS//2,'site-quartet hours.')
    print('Panel SHA-256',sha256((BASE/'panel.csv').read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
