"""Read-only bounded timing of Stage 3 on the same resource probe rows."""
import time

import torch
from torch.nn.functional import huber_loss

from pivot_stage2.common import write_json
from pivot_stage3.data import Windows, batchify
from pivot_stage3.models import PIVOT, UtilityScorer, blocks, permitted_bank
from pivot_stage3.settings import config as old_config
from pivot_stage3.workflow import masked_mse, utility_targets
from pivot_stage3_1.settings import ART
from pivot_stage3_1.train import inputs


def main():
    torch.set_num_threads(2)
    torch.manual_seed(2024)
    records=[]
    for dataset,h in [('stocknet',5),('caiso',168),('jena',168)]:
        c=old_config(dataset,h,'full_pivot')
        data=Windows(c,'train')
        first=len(data)//2
        batch=batchify([data[i] for i in range(first,first+8)],'cpu')
        teacher=PIVOT(c)
        start=time.perf_counter()
        losses=[]
        for r,num,text,legal in teacher.teacher_blocks(batch,True):
            y=batch['y'][:,r];mask=batch['ymask'][:,r]
            losses.append((masked_mse(num,y,mask)+masked_mse(text[...,0],y,mask&legal[...,0]))/2)
        torch.stack(losses).mean().backward()
        teacher_time=time.perf_counter()-start
        start=time.perf_counter()
        with torch.no_grad():
            labels=[]
            for r,num,text,legal in teacher.eval().teacher_blocks(batch):
                mask=legal & batch['ymask'][:,r].unsqueeze(-1)
                labels.append((r,utility_targets(num,text,batch['y'][:,r],mask),mask))
        label_time=time.perf_counter()-start
        scorer=UtilityScorer(c)
        encoder=teacher.encoder.eval().requires_grad_(False)
        start=time.perf_counter()
        pool=batch['candidates']
        with torch.no_grad():
            z=encoder(batch['x'],batch['xmask'])
        projected=scorer.text(permitted_bank(pool,batch))
        valid_count=sum(int(mask.sum()) for _,_,mask in labels)
        loss=0.
        for r,u,mask in labels:
            pred,_=teacher.utilities(batch,scorer,encoder,pool,r,z,projected)
            loss=loss+huber_loss(pred[mask],u[mask].clamp(-3,3),reduction='sum')
        (loss/max(1,valid_count)).backward()
        scorer_time=time.perf_counter()-start
        scorer.requires_grad_(False)
        model=PIVOT(c)
        since=time.perf_counter()
        pred=model(inputs(batch),scorer,encoder)
        masked_mse(pred,batch['y'],batch['ymask']).backward()
        forecast_train=time.perf_counter()-since
        records.append(dict(dataset=dataset,horizon=h,batch=8,m=32,k=4,teacher_forward_backward=teacher_time,
                            singleton_label_seconds=label_time,scorer_forward_backward=scorer_time,
                            forecast_forward_backward=forecast_train,records=valid_count,optimizer_steps=0))
    write_json(ART/'stage3_baseline_cost.json',dict(records=records,device='cpu',optimizer_steps=0))


if __name__=='__main__':
    main()
