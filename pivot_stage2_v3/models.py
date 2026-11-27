from pivot_stage2.models import build_model as numeric_build,PIVOT
from torch import nn
import torch
class WeatherPIVOT(PIVOT):
 def __init__(self,**config):
  super().__init__(**config);self.text_metadata_projection=nn.Linear(3,384,bias=False)
 def forward(self,x_num,x_mask,text_embeddings=None,text_mask=None,text_time_features=None,**kwargs):
  if text_embeddings is not None and text_time_features is not None:
   safe=torch.where(text_mask.unsqueeze(-1),text_time_features,0)
   text_embeddings=text_embeddings+self.text_metadata_projection(safe)
  return super().forward(x_num=x_num,x_mask=x_mask,text_embeddings=text_embeddings,text_mask=text_mask)
def build_model(config):
 config=dict(config)
 if config.get('name','pivot')=='pivot':config.pop('name',None);return WeatherPIVOT(**config)
 return numeric_build(config)
