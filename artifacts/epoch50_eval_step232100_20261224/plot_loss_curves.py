import json, csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

run=Path(r'D:\2222\formal_her2_anchored_pair_seed1234_20261221')
out=Path(r'D:\2222\formal_her2_anchored_pair_seed1234_20261221\eval_step232100')
logs=[]
for name in ('train.jsonl','resume_from45500_v2.jsonl','resume_after_cache_repair.jsonl'):
    with (run/name).open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if isinstance(row.get('groups'),(int,float)) and 'generator_loss' in row:
                logs.append(row)
logs.sort(key=lambda x:x['groups'])
# De-duplicate on step in case log handoffs repeat a boundary record.
by_step={int(row['groups']):row for row in logs}
logs=[by_step[k] for k in sorted(by_step)]
x=np.array([r['groups']/4642.0 for r in logs])
keys=('generator_loss','flow_loss','flow_bridge_loss','flow_local_dab_loss','nce_loss','adversarial_loss','critic_loss','policy_loss','policy_quality_surrogate_loss')
for r in logs:
    for k in keys:
        if k not in r: r[k]=float('nan')
with (out/'loss_curve_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=['groups','epoch_estimate',*keys]);w.writeheader()
    for xx,r in zip(x,logs): w.writerow({'groups':r['groups'],'epoch_estimate':xx,**{k:r[k] for k in keys}})

def smooth(y,window=11):
    y=np.asarray(y,dtype=float)
    result=np.full_like(y,np.nan)
    for i in range(len(y)):
        a=max(0,i-window//2); b=min(len(y),i+window//2+1)
        vals=y[a:b]; vals=vals[np.isfinite(vals)]
        if vals.size: result[i]=np.mean(vals)
    return result
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8})
fig,axs=plt.subplots(3,2,figsize=(13,10),sharex=True,constrained_layout=True)
fig.suptitle('MIST-HER2 joint training losses — seed 1234, epoch 1–50\nThin: logged values | Thick: 11-record moving mean',fontsize=13)
panels=[
 ('Total generator and flow loss',['generator_loss','flow_loss']),
 ('Flow components',['flow_bridge_loss','flow_local_dab_loss']),
 ('PatchNCE',['nce_loss']),
 ('Generator adversarial and critic',['adversarial_loss','critic_loss']),
 ('PPO policy objectives',['policy_loss','policy_quality_surrogate_loss']),
]
labels={'generator_loss':'Generator total','flow_loss':'Flow total','flow_bridge_loss':'CFM bridge','flow_local_dab_loss':'Local DAB term','nce_loss':'PatchNCE','adversarial_loss':'Generator adversarial','critic_loss':'Critic','policy_loss':'PPO policy','policy_quality_surrogate_loss':'PPO quality surrogate'}
for ax,(title,series) in zip(axs.flat,panels):
    for j,k in enumerate(series):
        y=np.array([r[k] for r in logs],dtype=float)
        color=f"C{j}"
        ax.plot(x,y,color=color,alpha=.20,linewidth=.7)
        ax.plot(x,smooth(y),color=color,linewidth=1.7,label=labels[k])
    ax.set_title(title);ax.set_ylabel('logged loss');ax.grid(True,alpha=.22)
    ax.legend(loc='best',frameon=False)
ax=axs.flat[-1];ax.axis('off')
ax.text(.02,.95,'Effective config used by the evaluated checkpoint',weight='bold',va='top',fontsize=10)
ax.text(.02,.78,'Generator: Flow DAB spatial = 1.0\nNew global tissue DAB mass: not enabled\nLegacy DAB mass = 0.0 (inactive)\nPatchNCE = 1.0\nAdversarial = 1.0\n\nPPO: color/style = 6.3012\nPPO spatial DAB = 0.2048\n\nRaw loss magnitudes are not gradient contributions.\nFlow bridge and local DAB use different scales; gradient\nalignment/projection is enabled in this run.',va='top',fontsize=9,linespacing=1.45)
for ax in axs[-1,:]: ax.set_xlabel('Epoch (groups / 4,642)')
for ax in axs.flat[:-1]:
    for e in range(5,51,5): ax.axvline(e,color='0.4',alpha=.10,linewidth=.7)
fig.savefig(out/'loss_curves_epoch50.png',dpi=180,bbox_inches='tight')
plt.close(fig)
print('logged points:',len(logs),'range:',x[0],x[-1])
print(out/'loss_curves_epoch50.png')
