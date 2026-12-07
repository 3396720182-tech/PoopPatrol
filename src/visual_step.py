#!/usr/bin/env python3
"""Simulated single-step interface for image-servo proposals.

No CAN/SSH adapter is provided. Simulation tests sequencing only, not motor
physics, collision clearance, or hardware stop behavior.
"""
import argparse,json,math
from pathlib import Path
from visual_servo import vector,fit,propose

class SimulatedArm:
    mode='simulation'
    def __init__(self,q_deg):
        self.q=vector(q_deg,3);self.time=0.;self.moves=0;self.stopped=False
        self.fail_at=None;self.max_speed_deg_s=0.
    def snapshot(self):
        if self.fail_at is not None and self.moves>=self.fail_at:
            raise RuntimeError('simulated feedback loss')
        return {'q_deg':list(self.q),'time':self.time,'enabled':not self.stopped}
    def advance(self,q,dt):
        self.max_speed_deg_s=max(self.max_speed_deg_s,max(abs(x-y)/dt for x,y in zip(q,self.q)))
        self.q=list(q);self.time+=dt;self.moves+=1
    def stop(self):self.stopped=True

class StepRunner:
    def __init__(self,backend):self.arm=backend;self.used_frames=set()
    def apply(self,p):
        if self.arm.mode!='simulation':raise ValueError('no validated hardware adapter is available')
        if p['status']!='proposal_only' or p['joints']!=['J1','J2','J3']:
            raise ValueError('only a J1/J2/J3 positioning proposal is accepted')
        start=vector(p['start_q_deg'],3);delta=vector(p['delta_deg'],3)
        norm=math.sqrt(sum(x*x for x in delta))
        if max(abs(x) for x in delta)>.250001 or norm>.300001:raise ValueError('step exceeds bounds')
        frames=p['frame_ids']
        if len(frames)!=2 or not all(isinstance(x,str) and x for x in frames) or len(set(frames))!=2:
            raise ValueError('two distinct frame IDs required')
        if any(x in self.used_frames for x in frames):raise ValueError('new images required for each step')
        expiry=p['expires_at']
        if not isinstance(expiry,(int,float)) or not math.isfinite(expiry) or not 0<=expiry-self.arm.time<=2+1e-9:
            raise ValueError('expired or invalid proposal time')
        initial=self.arm.snapshot()
        if not initial['enabled'] or max(abs(x-y) for x,y in zip(vector(initial['q_deg'],3),start))>.05:
            raise ValueError('pose changed since observation or backend stopped')
        self.used_frames.update(frames)
        # Cubic easing has maximum speed 1.5*delta/duration.
        duration=max(.2,1.5*max(abs(x) for x in delta)/.5)
        count=math.ceil(duration/.01);dt=duration/count
        try:
            for i in range(1,count+1):
                state=self.arm.snapshot()
                if not state['enabled'] or not 0<=self.arm.time-state['time']<=.1:raise RuntimeError('feedback not valid')
                if self.arm.time>expiry:raise RuntimeError('proposal expired during execution')
                t=i/count;s=t*t*(3-2*t)
                self.arm.advance([q+s*d for q,d in zip(start,delta)],dt)
            self.arm.snapshot()
        except Exception as e:
            self.arm.stop()
            return {'status':'aborted','reason':str(e),'executed_on_hardware':False,'simulated':True}
        return {'status':'awaiting_new_images','q_deg':list(self.arm.q),'executed_on_hardware':False,'simulated':True,'consumed_frames':frames}


def demonstration():
    # All images/features in this example are synthetic, not camera observations.
    arm=SimulatedArm([0.,270.,0.]);runner=StepRunner(arm)
    reference=list(arm.q);origin=[20.,30.,10.,15.]
    jacobian=[[10.,0.,0.],[0.,10.,0.],[2.,0.,10.],[0.,2.,10.]]
    def features(q):return [f+sum(row[i]*(q[i]-reference[i]) for i in range(3)) for f,row in zip(origin,jacobian)]
    samples=[{'q_deg':reference,'features_px':origin}]
    for i in range(3):
        q=reference.copy();q[i]+=.2;samples.append({'q_deg':q,'features_px':features(q)})
    model=fit(samples,arm.time,'synthetic-layout');log=[]
    for i in range(30):
        observation={'time':arm.time,'layout':'synthetic-layout','q_deg':list(arm.q),'features_px':features(arm.q),'views_clear':True,'frame_ids':[f'synthetic-global-{i}',f'synthetic-wrist-{i}']}
        p=propose(model,observation,now=arm.time)
        if p['status']!='proposal_only':
            log.append({'status':p['status'],'error_px':p['error_px']});break
        outcome=runner.apply(p)
        log.append({'step':i+1,'error_px':p['error_px'],'delta_deg':p['delta_deg'],'outcome':outcome})
        if outcome['status']=='aborted':break
    return {'source':'synthetic_linear_image_model','executed_on_hardware':False,'simulated_only':True,'steps':log,'final_features_px':features(arm.q),'max_simulated_speed_deg_s':arm.max_speed_deg_s}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo-output',required=True,type=Path);a=p.parse_args()
    result=demonstration();a.demo_output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'simulated_only':True,'steps':len(result['steps']),'final_features_px':result['final_features_px'],'max_speed_deg_s':result['max_simulated_speed_deg_s'],'output':str(a.demo_output)},indent=2))
