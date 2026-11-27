from pivot_stage2.common import ROOT,sha,digest,read_json,write_json,verify,seal,new_directory,versions
DATA=ROOT/'dataset/PIVOT/stage2_v3'
ART=ROOT/'artifacts/pivot_stage2/v3'
HOUR=3600*10**9
HORIZONS=(24,72,168)
TZS=('pacific','utc','fixed_pst')
OFFICES={'AFDMTR':'KMTR','AFDSGX':'KSGX','AFDLOX':'KLOX','AFDSTO':'KSTO','AFDHNX':'KHNX'}
