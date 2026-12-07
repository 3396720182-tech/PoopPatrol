#!/usr/bin/env python3
"""Offline local image-servo proposals; never imports a motor driver or sends CAN.

Features: [global tip_u-target_u, global tip_v-target_v,
           wrist target_u-desired_u, wrist target_v-desired_v].
Coordinates are pixels at an unchanged resolution/camera arrangement. A local
map must come from measured joint changes, not guessed VLM joint commands.
Image alignment alone does not establish depth, clearance, or successful grasp.
"""
import argparse,json,math,time
from pathlib import Path


def vector(value,n):
    if len(value)!=n or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in value):
        raise ValueError('invalid finite numeric vector')
    return list(value)


def solve(a,b):
    rows=[list(row)+[v] for row,v in zip(a,b)]
    for i in range(3):
        p=max(range(i,3),key=lambda k:abs(rows[k][i]))
        if abs(rows[p][i])<1e-9:raise ValueError('rank deficient local mapping')
        rows[i],rows[p]=rows[p],rows[i]
        d=rows[i][i];rows[i]=[x/d for x in rows[i]]
        for k in range(3):
            if k!=i:
                d=rows[k][i];rows[k]=[x-d*y for x,y in zip(rows[k],rows[i])]
    return [rows[i][3] for i in range(3)]


def fit(samples,captured_at,layout):
    if len(samples)<4 or not layout:raise ValueError('need reference and measured changes in three joints')
    q0=vector(samples[0]['q_deg'],3);f0=vector(samples[0]['features_px'],4)
    dq=[];df=[]
    for sample in samples[1:]:
        q=vector(sample['q_deg'],3);f=vector(sample['features_px'],4)
        delta=[x-y for x,y in zip(q,q0)]
        if max(abs(x) for x in delta)>.5:raise ValueError('mapping samples exceed local probe range')
        dq.append(delta);df.append([x-y for x,y in zip(f,f0)])
    gram=[[sum(row[i]*row[j] for row in dq) for j in range(3)] for i in range(3)]
    jacobian=[solve(gram,[sum(x[i]*y[k] for x,y in zip(dq,df)) for i in range(3)]) for k in range(4)]
    # Reject an unobservable joint direction instead of hiding it with damping.
    jtj=[[sum(row[i]*row[j] for row in jacobian) for j in range(3)] for i in range(3)]
    solve(jtj,[1,1,1])
    residual=math.sqrt(sum((sum(jacobian[k][i]*x[i] for i in range(3))-y[k])**2 for x,y in zip(dq,df) for k in range(4))/(4*len(dq)))
    if residual>2:raise ValueError('inconsistent image-motion mapping')
    return {'schema':1,'time':captured_at,'layout':layout,'reference_q_deg':q0,'jacobian_px_per_deg':jacobian,'fit_residual_px':residual,'source':'measured_local_samples'}


def propose(model,observation,now=None):
    now=time.time() if now is None else now
    for t,age in [(observation['time'],2.),(model['time'],120.)]:
        if not isinstance(t,(int,float)) or not math.isfinite(t) or not 0<=now-t<=age:raise ValueError('stale or future observation/mapping')
    if observation.get('views_clear') is not True:raise ValueError('views not confirmed clear')
    if len(set(observation.get('frame_ids',[])))!=2:raise ValueError('two distinct frame references required')
    if observation['layout']!=model['layout']:raise ValueError('camera layout changed')
    q=vector(observation['q_deg'],3);ref=vector(model['reference_q_deg'],3)
    if max(abs(x-y) for x,y in zip(q,ref))>3:raise ValueError('outside local mapping neighborhood')
    f=vector(observation['features_px'],4)
    j=[vector(row,3) for row in model['jacobian_px_per_deg']]
    if len(j)!=4:raise ValueError('invalid jacobian')
    a=[[sum(row[i]*row[k] for row in j) for k in range(3)] for i in range(3)]
    solve(a,[1,1,1])
    for i in range(3):a[i][i]+=1.
    delta=solve(a,[-sum(row[i]*v for row,v in zip(j,f)) for i in range(3)])
    norm=math.sqrt(sum(x*x for x in delta))
    scale=min(1.,.3/max(norm,1e-12),.25/max(max(abs(x) for x in delta),1e-12))
    delta=[x*scale for x in delta]
    err=math.sqrt(sum(x*x for x in f))
    aligned=max(abs(x) for x in f)<=3
    if aligned:delta=[0,0,0]
    after=[v+sum(row[i]*delta[i] for i in range(3)) for row,v in zip(j,f)]
    return {'status':'aligned_requires_depth_and_grasp_check' if aligned else 'proposal_only','joints':['J1','J2','J3'],'delta_deg':delta,'start_q_deg':q,'error_px':err,'predicted_error_px':math.sqrt(sum(x*x for x in after)),'expires_at':observation['time']+2,'frame_ids':observation['frame_ids'],'executed':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fit');f.add_argument('samples');f.add_argument('output')
    f=sub.add_parser('propose');f.add_argument('model');f.add_argument('observation')
    a=p.parse_args()
    if a.command=='fit':
        data=json.loads(Path(a.samples).read_text());result=fit(data['samples'],data['time'],data['layout'])
        Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
    else:print(json.dumps(propose(json.loads(Path(a.model).read_text()),json.loads(Path(a.observation).read_text())),indent=2))

if __name__=='__main__':main()
