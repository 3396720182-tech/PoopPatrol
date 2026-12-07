#!/usr/bin/env python3
"""Yellow candidate localization on real saved frames plus read-only joint state.

A visible-color centroid is an image measurement, not a 3D grasp point. The ROI
is selected for this camera arrangement by the chat VLM. No motor commands.
"""
import argparse,colorsys,concurrent.futures,json,math,shlex,time
from pathlib import Path
from dual_camera import command


def locate_yellow(rgb,width,height,roi,min_area=30):
    if width<=0 or height<=0 or len(rgb)!=width*height*3:raise ValueError('invalid RGB frame')
    x0,y0,x1,y1=roi
    if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError('invalid normalized ROI')
    left,top,right,bottom=int(x0*width),int(y0*height),int(x1*width),int(y1*height)
    mask=set()
    for y in range(top,bottom):
        for x in range(left,right):
            i=(y*width+x)*3;r,g,b=rgb[i:i+3]
            h,s,v=colorsys.rgb_to_hsv(r/255,g/255,b/255)
            if .10<=h<=.20 and s>=.45 and v>=.25:mask.add(y*width+x)
    candidates=[]
    while mask:
        seed=mask.pop();todo=[seed];component=[]
        while todo:
            pos=todo.pop();component.append(pos);x,y=pos%width,pos//width
            for nx,ny in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if not(left<=nx<right and top<=ny<bottom):continue
                neighbor=ny*width+nx
                if neighbor in mask:mask.remove(neighbor);todo.append(neighbor)
        if len(component)<min_area:continue
        xs=[i%width for i in component];ys=[i//width for i in component]
        bounds=[min(xs),min(ys),max(xs)+1,max(ys)+1]
        clipped=bounds[0]==left or bounds[1]==top or bounds[2]==right or bounds[3]==bottom
        candidates.append({'area_px':len(component),'bbox_px':bounds,'visible_color_centroid_px':[sum(xs)/len(xs),sum(ys)/len(ys)],'clipped_by_frame_or_roi':clipped})
    candidates.sort(key=lambda x:x['area_px'],reverse=True)
    result={'method':'yellow_color_components','roi':list(roi),'candidates':candidates,'target_center_px':None}
    if not candidates:return {**result,'status':'not_found'}
    if len(candidates)>1 and candidates[1]['area_px']>=.35*candidates[0]['area_px']:
        return {**result,'status':'ambiguous'}
    selected=candidates[0]
    return {**result,**selected,'target_center_px':None if selected['clipped_by_frame_or_roi'] else selected['visible_color_centroid_px'],'status':'clipped' if selected['clipped_by_frame_or_roi'] else 'visible'}


def analyze_frame(frame,roi):
    if not frame['ok']:raise ValueError('camera capture failed')
    w,h=640,360
    rgb=command(['ffmpeg','-hide_banner','-loglevel','error','-i',frame['path'],'-vf',f'scale={w}:{h}','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],8)
    result=locate_yellow(rgb,w,h,roi)
    sx,sy=frame['width']/w,frame['height']/h
    # Convert back to source pixels. Precision remains limited by downsampling.
    for candidate in result['candidates']:
        b=candidate['bbox_px'];candidate['bbox_source_px']=[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
    center=result['target_center_px']
    result['target_center_source_px']=None if center is None else [center[0]*sx,center[1]*sy]
    if 'bbox_px' in result:
        b=result['bbox_px'];result['bbox_source_px']=[b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy]
    result['measurement_kind']='visible color centroid, not calibrated grasp center'
    result['path']=frame['path'];result['working_resolution']=[w,h]
    return result


def joint_snapshot(helper):
    code='''import sys,json,math,time
sys.path.insert(0,'/home/sunrise/touch3')
import touch3_keys_faultfix as m
b=m.Bus('can1')
j={n:m.Joint(n,s) for n,s in m.SPEC.items()}
for x in j.values():
 if not x.load(b):raise RuntimeError('missing register feedback')
c=m.Ctl(b,j,0);c.refresh()
if any(time.time()-x.last_rx>.5 for x in j.values()):raise RuntimeError('missing state feedback')
print(json.dumps({n:{'encoder_deg':math.degrees(x.q),'state':x.err,'coil_c':x.coil} for n,x in j.items()}))
'''
    started=time.time();data=command(['sh',str(helper),'timeout 8s python3 -c '+shlex.quote(code)],10)
    return {'local_request_started':started,'local_request_finished':time.time(),'joints':json.loads(data)}


def observe(manifest,helper,roi_global):
    data=json.loads(Path(manifest).read_text());frames={x['role']:x for x in data['frames']}
    if not data['both_available']:raise ValueError('two current images required')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        g=pool.submit(analyze_frame,frames['global'],roi_global)
        w=pool.submit(analyze_frame,frames['wrist'],(0,0,1,1))
        j=pool.submit(joint_snapshot,helper)
        global_result,wrist_result,joints=g.result(),w.result(),j.result()
    return {'capture_id':data['capture_id'],'analyzed_at_unix':time.time(),'global':global_result,'wrist':wrist_result,'feedback':joints,'shutter_synchronized':False,'images_and_feedback_synchronized':False,'motor_commands_sent':False,'ready_for_grasp':False,'remaining':['measured image-to-joint mapping','validated hardware execution and stop behavior','depth/contact and gripper confirmation']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path);p.add_argument('--ssh-helper',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--global-roi',required=True,help='VLM-selected normalized x0,y0,x1,y1 for this frame')
    a=p.parse_args();roi=tuple(float(x) for x in a.global_roi.split(','))
    result=observe(a.manifest,a.ssh_helper,roi);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'global_status':result['global']['status'],'global_target_center_source_px':result['global']['target_center_source_px'],'wrist_status':result['wrist']['status'],'joints':result['feedback']['joints'],'ready_for_grasp':False,'output':str(a.output)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
