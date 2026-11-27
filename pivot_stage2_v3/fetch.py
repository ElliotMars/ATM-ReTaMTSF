"""Finite, cached public requests. No credentials, paid services or reanalysis."""
import argparse
import time
from urllib.parse import urlencode
import requests
import pandas as pd
from .common import DATA, ART, sha, digest, read_json, write_json

class Client:
    def __init__(self,directory=None):
        from pathlib import Path
        self.root=Path(directory) if directory else DATA/'sources'; self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'requests.json'
        self.state=read_json(self.path) if self.path.exists() else {'records':{},'attempts':[],'download_bytes':0}
        self.session=requests.Session()
        self.session.headers['User-Agent']='PIVOT-CAISO-NWS-research/3.0'
    def get(self,url,limit=20*1024**2):
        key=digest(url); path=self.root/(key+'.raw')
        old=self.state['records'].get(key)
        if old:
            assert sha(path)==old['sha256'], 'Cached source changed'
            return path,old
        if any(a.get('url')==url and a.get('status') in (401,403,429) for a in self.state['attempts']):
            raise ValueError('Prior access/service limit for this URL; no repeat request')
        for retry in range(3):
            if self.state['download_bytes']+limit>600*1024**2: raise ValueError('v2 download budget exceeded')
            attempt={'url':url}; self.state['attempts'].append(attempt)
            try:
                with self.session.get(url,timeout=(15,90),stream=True) as r:
                    attempt['status']=r.status_code
                    r.raise_for_status()
                    body=bytearray()
                    for chunk in r.iter_content(65536):
                        body.extend(chunk); self.state['download_bytes']+=len(chunk)
                        if len(body)>limit: raise ValueError('Response limit exceeded')
                    path.write_bytes(body)
                    info={'url':url,'final_url':r.url,'bytes':len(body),'sha256':sha(path),'retrieved_utc':pd.Timestamp.now(tz='UTC').isoformat()}
                    self.state['records'][key]=info;write_json(self.path,self.state)
                    return path,info
            except (requests.RequestException,ValueError) as e:
                attempt['error']=str(e);write_json(self.path,self.state)
                if attempt.get('status') in (400,401,403,404,429) or retry==2 or isinstance(e,ValueError): raise
                time.sleep(2**retry)
        raise RuntimeError('Unreachable')

