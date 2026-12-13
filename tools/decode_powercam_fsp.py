"""Extract original audio and screen frames from the public PowerCam 7 FSP recordings."""
from pathlib import Path
import argparse,struct,json,subprocess,datetime,wave,zlib
def packets(data):
    pos=4096
    while pos+9<=len(data):
        kind=data[pos];size,timestamp=struct.unpack_from('<II',data,pos+1)
        if size<9 or pos+size>len(data):raise ValueError(f'Invalid packet at {pos}')
        yield kind,timestamp,data[pos+9:pos+size],pos
        pos+=size
    if data[pos:] not in (b'',b'\0'*5):raise ValueError(f'Unexpected final bytes at {pos}')
def decode_audio(data,destination):
    import av,numpy as np
    bitrate=struct.unpack_from('<H',data,32)[0]*1000
    rate=struct.unpack_from('<H',data,34)[0];channels=data[36]
    if data[28:32]!=b'OGG\0' or channels!=1:raise ValueError('This recording requires another codec configuration.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    template=destination.parent/(destination.stem+'.codec-template.ogg')
    cmd=['D:/TOBI-Windows-Downloader/tools/ffmpeg.exe','-hide_banner','-loglevel','error','-f','lavfi','-i',f'anullsrc=r={rate}:cl=mono','-t','1','-c:a','libvorbis','-b:a',str(bitrate),'-y',str(template)]
    subprocess.run(cmd,check=True,capture_output=True)
    with av.open(str(template)) as c:extradata=c.streams.audio[0].codec_context.extradata
    av.logging.set_level(av.logging.PANIC)
    decoder=None;total=0;counts={'reset_packets':0,'regular_packets':0,'codec_packets':0,'decoded_frames':0};peak=0.0
    with wave.open(str(destination),'wb') as wf:
        wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(rate)
        for kind,ms,payload,offset in packets(data):
            if kind not in (0xfd,0xfe):continue
            if kind==0xfd:
                decoder=av.CodecContext.create('vorbis','r');decoder.extradata=extradata;counts['reset_packets']+=1
            else:counts['regular_packets']+=1
            if decoder is None:raise ValueError('Audio starts without its overlap packet.')
            expected=ms*rate//1000
            if total!=expected:raise ValueError(f'Audio timeline disagreement at {ms} ms: {total} vs {expected}')
            index=0;chunk_samples=[]
            while index<len(payload):
                size=struct.unpack_from('<H',payload,index)[0];index+=2
                packet=payload[index:index+size];index+=size
                if len(packet)!=size:raise ValueError(f'Incomplete audio packet at {offset}')
                counts['codec_packets']+=1
                for frame in decoder.decode(av.Packet(packet)):
                    array=frame.to_ndarray().reshape(-1)
                    chunk_samples.append(array);counts['decoded_frames']+=1
            if index!=len(payload):raise ValueError(f'Audio packet boundary mismatch at {offset}')
            array=np.concatenate(chunk_samples) if chunk_samples else np.array([],dtype=np.float32)
            if len(array):
                peak=max(peak,float(np.max(np.abs(array))))
                wf.writeframesraw((np.clip(array,-1,1)*32767).astype('<i2').tobytes())
                total+=len(array)
    expected_ms=struct.unpack_from('<I',data,8)[0]
    if total*1000!=expected_ms*rate:raise ValueError(f'Decoded duration {total/rate} differs from {expected_ms/1000}')
    return {'path':str(destination),'codec':'Vorbis','sample_rate':rate,'channels':channels,'bitrate':bitrate,'samples':total,'duration_seconds':total/rate,'original_duration_seconds':expected_ms/1000,'peak':peak,'packet_counts':counts,'timeline':'Every packet starts at its original timestamp; all samples retained.','codec_setup':'FFmpeg libvorbis header with original rate, channel count and bitrate; original compressed audio packets decoded by PyAV.','template_path':str(template)}
def extract_frames(data,destination):
    from PIL import Image
    width,height=struct.unpack_from('<HH',data,4)
    destination.mkdir(parents=True,exist_ok=True);canvas=Image.new('RGB',(width,height),'white');records=[]
    for kind,ms,payload,offset in packets(data):
        if kind!=0xff:continue
        bits,flags,left,top,right,bottom=struct.unpack_from('<6H',payload)
        w,h=right-left+1,bottom-top+1
        raw=zlib.decompress(payload[12:])
        if bits!=32 or len(raw)!=w*h*4:raise ValueError(f'Image configuration at {offset}: {bits}, {w}, {h}, {len(raw)}')
        patch=Image.frombytes('RGB',(w,h),raw,'raw','BGRX',0,-1)
        canvas.paste(patch,(left,height-1-bottom))
        path=destination/f'frame-{ms:010d}.webp'
        canvas.save(path,'WEBP',quality=92)
        records.append({'path':path.as_posix(),'milliseconds':ms,'seconds':ms/1000,'width':width,'height':height,'updated_rectangle':[left,top,right,bottom],'composite_top_left':[left,height-1-bottom],'source_offset':offset})
    return {'original_dimensions':[width,height],'frame_count':len(records),'frames':records,'pixel_layout':'Original lossless zlib BGRX bitmap; bottom-up DIB rows reconstructed top-down.','rectangle_coordinates':'Inclusive source rectangle measured from bottom left; top-down paste y = canvas_height - 1 - bottom.','cursor':'Screen image updates retained; pointer-only movement packets omitted.'}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('--audio');ap.add_argument('--frames');ap.add_argument('--report',required=True);a=ap.parse_args()
    data=Path(a.source).read_bytes()
    result={'source':a.source,'created':datetime.datetime.now(datetime.timezone.utc).isoformat(),'format':'PowerCam FSP version 7 original media.fs','status':'extracted_pending_source_read'}
    if a.audio:result['audio']=decode_audio(data,Path(a.audio))
    if a.frames:result['screen']=extract_frames(data,Path(a.frames))
    out=Path(a.report);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='screen'}|({'screen_frame_count':result['screen']['frame_count']} if 'screen' in result else {}),ensure_ascii=False),flush=True)
