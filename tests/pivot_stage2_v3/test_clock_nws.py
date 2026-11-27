import hashlib,zipfile
import pandas as pd
import pytest
from pivot_stage2_v3.timezone import to_utc
from pivot_stage2_v3.nws import parse_zip
from pivot_stage2_v3.acquire import nws_url

@pytest.mark.parametrize('year',[2018,2019,2020,2021,2022,2023,2024,2025])
@pytest.mark.parametrize('month,offset',[(1,8),(7,7)])
def test_pacific_winter_summer_offsets(year,month,offset):
 t=pd.Timestamp(year,month,15,12)
 assert to_utc([t],'pacific')[0]==t.tz_localize('UTC')+pd.Timedelta(hours=offset)
 assert to_utc([t],'fixed_pst')[0]==t.tz_localize('UTC')+pd.Timedelta(hours=8)
 assert to_utc([t],'utc')[0]==t.tz_localize('UTC')

@pytest.mark.parametrize('day,hour',[('2021-03-14',2),('2021-11-07',1),('2024-03-10',2),('2024-11-03',1)])
def test_dst_unresolved_not_silently_inferred(day,hour):
 t=pd.Timestamp(day)+pd.Timedelta(hours=hour,minutes=10)
 assert to_utc([t],'pacific').isna()[0]

def test_duplicate_zip_names_keep_original_and_later_correction(tmp_path):
 a=b'000\nFXUS66 KMTR 011119\nAFDMTR\n\nOriginal clear weather.\n'
 b=b'001\nFXUS66 KMTR 011124 CCA\nAFDMTR\n\nCorrected cloudy weather.\n'
 p=tmp_path/'afd.zip'
 with zipfile.ZipFile(p,'w') as z:
  z.writestr('AFDMTR_201803011119.txt',a);z.writestr('AFDMTR_201803011119.txt',b)
 records,issues=parse_zip(p,'https://synthetic.invalid','2018-03-01T00:00Z','2018-03-02T00:00Z')
 assert not issues and len(records)==2
 assert records[0]['text']!=records[1]['text'] and records[0]['document_id']!=records[1]['document_id']
 assert records[0]['issued_at_ns']<records[1]['issued_at_ns'] and records[1]['revision']=='CCA'
 assert records[0]['raw_body_sha256']==hashlib.sha256(a).hexdigest()
 assert all(r['received_at'] is None for r in records)

def test_query_all_actual_office_codes_and_UTC_boundaries():
 u=nws_url(['AFDMTR','AFDSGX','AFDLOX','AFDSTO','AFDHNX'],'2024-01-01T00:00Z','2024-02-01T00:00Z')
 assert 'limit=9999' in u and 'AFDHNX' in u and 'fmt=zip' in u
 with pytest.raises(ValueError):nws_url(['AFDXXX'],'2024-01-01T00:00Z','2024-01-02T00:00Z')

def test_long_bulletin_keeps_late_weather_information():
 from transformers import AutoTokenizer
 from pivot_stage2_v3.common import ROOT
 from pivot_stage2_v3.text_prepare import split_bulletin
 tok=AutoTokenizer.from_pretrained(ROOT/'dataset/PIVOT/stage2_v1/stocknet/text/minilm',local_files_only=True)
 text='FXUS66 KMTR 011119\nAFDMTR\n\n.DISCUSSION...\n\n'+('Coastal clouds and gusty winds are expected. '*100)+'\n\nHeavy mountain snow will continue tomorrow.'
 chunks=split_bulletin(text,'AFDMTR',tok)
 assert len(chunks)>3 and any('Heavy mountain snow will continue tomorrow.' in x[0] for x in chunks)
 assert all(len(tok.encode(x[2]))<=128 for x in chunks)
