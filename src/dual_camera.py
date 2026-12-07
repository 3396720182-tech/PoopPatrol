#!/usr/bin/env python3
"""Acquire two stills for this chat's visual analysis. No motor imports/commands.

Each output includes a local monotonic acquisition interval. These cameras are
NOT shutter synchronized. Failed capture never falls back to an old image.
"""
import argparse,base64,concurrent.futures,datetime,json,os,re,shlex,signal,struct,subprocess,time
from pathlib import Path


def command(argv,timeout):
    p=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        out,err=p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.communicate()
        raise RuntimeError('capture timed out; local capture process group terminated')
    if p.returncode:raise RuntimeError('capture failed: '+err.decode(errors='replace')[-600:])
    return out


def jpeg_size(data):
    if not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):raise ValueError('incomplete JPEG')
    i=2
    while i<len(data)-4:
        if data[i]!=255:raise ValueError('invalid JPEG marker')
        while data[i]==255:i+=1
        marker=data[i];i+=1
        if marker in (0xd8,0xd9,0x01) or 0xd0<=marker<=0xd7:continue
        size=int.from_bytes(data[i:i+2],'big')
        if size<2 or i+size>len(data):raise ValueError('invalid JPEG segment')
        if marker in (0xc0,0xc1,0xc2):
            if size<8:raise ValueError('invalid JPEG dimensions')
            h,w=struct.unpack('>HH',data[i+3:i+7]);return w,h
        i+=size
    raise ValueError('missing JPEG dimensions')


def choose_ace(text):
    section=text.split('AVFoundation video devices:')[-1].split('AVFoundation audio devices:')[0]
    hits=re.findall(r'\[(\d+)\] Insta360 Ace Pro 2\s*$',section,re.M)
    if len(hits)!=1:raise RuntimeError('Ace Pro 2 not uniquely enumerated')
    return hits[0]


def global_frame(timeout):
    # ffmpeg returns nonzero when listing devices; listing is discovery only.
    p=subprocess.Popen(['ffmpeg','-hide_banner','-f','avfoundation','-list_devices','true','-i',''],stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:_,err=p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGKILL);p.communicate();raise RuntimeError('camera enumeration timed out')
    device=choose_ace(err.decode(errors='replace'))
    data=command(['ffmpeg','-hide_banner','-loglevel','error','-f','avfoundation','-framerate','30','-video_size','1920x1080','-pixel_format','uyvy422','-i',device+':none','-frames:v','1','-f','image2pipe','-vcodec','mjpeg','pipe:1'],timeout)
    return data,{'camera':'Insta360 Ace Pro 2','device_index':int(device)}


def wrist_frame(helper,timeout):
    # Read a device still directly, without starting a listening HTTP server.
    script='''import cv2,base64,json
cap=cv2.VideoCapture('/dev/video0',cv2.CAP_V4L2)
try:
 if not cap.isOpened():raise RuntimeError('wrist camera did not open')
 cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
 cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
 for _ in range(5):
  ok,frame=cap.read()
  if not ok:raise RuntimeError('wrist camera read failed')
 ok,jpg=cv2.imencode('.jpg',frame)
 if not ok:raise RuntimeError('wrist JPEG encoding failed')
 print(base64.b64encode(jpg).decode())
finally:cap.release()
'''
    remote='timeout '+str(int(timeout))+'s python3 -c '+shlex.quote(script)
    encoded=command(['sh',str(helper),remote],timeout+2)
    try:data=base64.b64decode(encoded.strip(),validate=True)
    except Exception:raise RuntimeError('wrist camera transport returned invalid image data') from None
    return data,{'camera':'RDK USB camera','device':'/dev/video0','placement':'unverified_until_visual_inspection'}


def capture(role,directory,fn):
    start=time.monotonic();wall=time.time()
    try:
        data,meta=fn();w,h=jpeg_size(data)
        path=directory/(role+'.jpg');path.write_bytes(data)
        return {'role':role,'ok':True,'path':str(path.resolve()),'width':w,'height':h,'started_unix':wall,'start_monotonic':start,'end_monotonic':time.monotonic(),**meta}
    except Exception as e:
        return {'role':role,'ok':False,'error':str(e),'started_unix':wall,'start_monotonic':start,'end_monotonic':time.monotonic()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ssh-helper',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=12,choices=range(3,31),metavar='3..30')
    a=p.parse_args();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    directory=a.output/stamp;directory.mkdir(parents=True,exist_ok=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(capture,'global',directory,lambda:global_frame(a.timeout)),pool.submit(capture,'wrist',directory,lambda:wrist_frame(a.ssh_helper,a.timeout))]
        frames=[x.result() for x in tasks]
    result={'schema':1,'capture_id':stamp,'frames':frames,'both_available':all(x['ok'] for x in frames),'shutter_synchronized':False,'motor_commands_sent':False}
    (directory/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['both_available'] else 1

if __name__=='__main__':raise SystemExit(main())
