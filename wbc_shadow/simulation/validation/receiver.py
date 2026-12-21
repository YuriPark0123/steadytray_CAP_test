"""In-process G1 message test. Network transport disabled on a separate domain."""
from pathlib import Path
import csv,sys,time,threading
import numpy as np
from cyclonedds.domain import Domain,DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.util import duration
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from observe import capture,unpack,read_messages,recording_reader,raw_frames

def single(reader,seconds):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        try: msg=reader.take_one(timeout=duration(milliseconds=50))
        except (TimeoutError,StopIteration): continue
        yield time.monotonic(),msg

def run(index,mode,stall,n=1500):
    topic=Topic(participant,'OfflineStateTest'+str(index),LowState_)
    reader=DataReader(participant,topic) if mode=='sdk' else recording_reader(participant,topic)
    writer=DataWriter(participant,topic)
    issued=np.zeros(n)
    def send():
        m=unitree_hg_msg_dds__LowState_()
        m.mode_machine=5
        start=time.monotonic()+.035
        for k in range(n):
            m.tick=k
            m.motor_state[0].q=k
            m.crc=crc.Crc(m)
            remaining=start+k*.001-time.monotonic()
            if remaining>0: time.sleep(remaining)
            issued[k]=time.monotonic()
            writer.write(m)
    thread=threading.Thread(target=send)
    def stalls(stream):
        nonlocal pauses
        due=None
        for row in stream:
            yield row
            if due is None: due=row[0]+.025
            if stall and row[0]>=due and pauses<59:
                due+=.025
                pauses+=1
                time.sleep(.0025)
    pauses=0
    thread.start()
    if mode=='deferred':
        frames=capture(stalls(raw_frames(reader,n*.001+.15)))
        rows=capture(unpack((stamp,LowState_.deserialize(raw)) for stamp,raw in frames))
    else:
        stream=(single if mode=='sdk' else read_messages)(reader,n*.001+.15)
        rows=capture(stalls(unpack(stream)))
    thread.join()
    assert rows and issued.min()>0 and all(not r and x[0]==k for t,k,x,r in rows)
    ids=np.array([k for t,k,x,r in rows])
    arrival=np.array([t for t,k,x,r in rows])
    assert (np.diff(ids)>0).all()
    lag=(arrival-issued[ids])*1000
    gap=np.diff(arrival)*1000
    result=dict(trial=index,mode=mode,pauses=pauses,stall_ms=2.5 if stall else 0,sent=n,received=len(ids),missed=n-len(ids),
                p50_ms=np.median(lag),p99_ms=np.percentile(lag,99),max_ms=lag.max(),max_gap_ms=gap.max(),over_4ms=sum(gap>4))
    print(result,flush=True)
    return result

if __name__=='__main__':
    domain=Domain(173,'<CycloneDDS><Domain><General><Transport>none</Transport><AllowMulticast>false</AllowMulticast></General><Discovery><ParticipantIndex>none</ParticipantIndex></Discovery></Domain></CycloneDDS>')
    participant=DomainParticipant(173)
    crc=CRC()
    rows=[]
    for i in range(3):
        for stall in [False,True]:
            modes=['sdk','deferred','persistent']
            for mode in modes[i:]+modes[:i]:
                rows.append(run(len(rows),mode,stall))
    with (here/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
