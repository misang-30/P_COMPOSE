#!/usr/bin/env python3
"""접촉 확정 손발 앵커와 2D COM으로 만드는 준정적 상대 지지 필요도.

홀드 위치는 영상 2D 픽셀 좌표이므로 실제 힘 센서나 3D 역동역학 결과가 아니다.
단, 접촉으로 확정된 홀드만 앵커로 두고 힘·모멘트 평형을 만족하는 최소-노름
해를 구해, 해당 자세에서 각 앵커가 맡는 *상대적인 균형 기여도*를 계산한다.
"""
from __future__ import annotations

import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

MHR70 = {"LH": (5, 7, 62), "RH": (6, 8, 41), "LF": (9, 11, 13), "RF": (10, 12, 14)}
# de Leva (1996) 남·녀 표의 평균 분절 질량비(% body mass). 팔·다리 값은 한쪽 분절이다.
SEGMENT_MASS_PCT = {"head":6.81,"trunk":43.015,"upper_arm":2.63,"forearm":1.50,"hand":0.585,"thigh":14.47,"shank":4.57,"foot":1.33}
DEFAULT_BODY_MASS_KG = 70.0

def _finite(p): return p is not None and all(math.isfinite(float(x)) for x in p)
def _dist(a,b): return math.sqrt(sum((a[i]-b[i])**2 for i in range(3)))
def _mid(a,b): return tuple((a[i]+b[i])/2 for i in range(3))

def _load_contacts(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8")); fps=float(raw.get("fps", 30))
    frames={int(x["frame_index"]): x for x in raw.get("frames", [])}
    events=raw.get("events", [])
    def at(frame):
        row=frames.get(frame)
        out={}
        for limb in MHR70:
            hit=(row or {}).get(limb, {})
            if hit.get("contact"): out[limb]={"hold_id":hit.get("hold_id"),"score":float(hit.get("score") or 0)}
        if row is None:
            for e in events:
                if int(e["start_frame"]) <= frame <= int(e["end_frame"]):
                    out[e["limb"]]={"hold_id":e.get("hold_id"),"score":float(e.get("mean_score") or 0)}
        return out
    return raw, fps, at

def _load_holds(path):
    if not Path(path).is_file(): return {}
    raw=json.loads(Path(path).read_text(encoding="utf-8")); raw=raw.get("holds",raw)
    out={}
    for h in raw:
        box=h.get("box") or h.get("bbox")
        if box and len(box)>=4:
            out[str(h.get("id"))]=((float(box[0])+float(box[2]))/2,(float(box[1])+float(box[3]))/2)
    return out

def _points(csv_path):
    p2,p3={},{}
    with open(csv_path,encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if int(r["person_index"]) != 0: continue
            target=p3 if r["data_type"]=="keypoint_3d" else p2 if r["data_type"]=="keypoint_2d" else None
            if target is None: continue
            try: target[int(r["point_index"])]=tuple(float(r[x]) for x in ("x","y","z") if x in r and r[x] != "")
            except (ValueError, TypeError): pass
    return p2,p3

def _com(p3,p2):
    """de Leva 평균 질량비로 segment COM을 합산한다. 관절 중간점은 MHR70에서의 근사다."""
    source=p3 if p3 else p2; dims=3 if p3 else 2; pieces=[]
    def add(mass, *indices):
        pts=[source[i] for i in indices if i in source and len(source[i])==dims and _finite(source[i])]
        if len(pts)==len(indices): pieces.append((mass,tuple(sum(p[d] for p in pts)/len(pts) for d in range(dims))))
    add(SEGMENT_MASS_PCT['head'],0); add(SEGMENT_MASS_PCT['trunk'],5,6,9,10)
    for shoulder,elbow,wrist,hip,knee,ankle in ((5,7,62,9,11,13),(6,8,41,10,12,14)):
        add(SEGMENT_MASS_PCT['upper_arm'],shoulder,elbow); add(SEGMENT_MASS_PCT['forearm'],elbow,wrist); add(SEGMENT_MASS_PCT['hand'],wrist)
        add(SEGMENT_MASS_PCT['thigh'],hip,knee); add(SEGMENT_MASS_PCT['shank'],knee,ankle); add(SEGMENT_MASS_PCT['foot'],ankle)
    if not pieces:return None
    total=sum(m for m,_ in pieces); return tuple(sum(m*p[d] for m,p in pieces)/total for d in range(dims))

def _cross(a,b,o): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
def _hull(pts):
    pts=sorted(set(pts))
    if len(pts)<3:return pts
    lo=[]
    for p in pts:
        while len(lo)>=2 and _cross(lo[-1],p,lo[-2])<=0:lo.pop()
        lo.append(p)
    hi=[]
    for p in reversed(pts):
        while len(hi)>=2 and _cross(hi[-1],p,hi[-2])<=0:hi.pop()
        hi.append(p)
    return lo[:-1]+hi[:-1]
def _inside(p, poly):
    if len(poly)<3:return False
    signs=[_cross(poly[(i+1)%len(poly)],p,poly[i]) for i in range(len(poly))]
    return min(signs)>=0 or max(signs)<=0
def _edge_distance(p,poly):
    if len(poly)<2:return None
    vals=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]; den=math.hypot(dx,dy)
        if den: vals.append(abs(dy*p[0]-dx*p[1]+b[0]*a[1]-b[1]*a[0])/den)
    return min(vals) if vals else None

def _solve_linear(matrix, vector):
    """작은 정방 행렬용 Gauss-Jordan 해법. 외부 수치 라이브러리에 의존하지 않는다."""
    n=len(vector); aug=[list(matrix[i])+[float(vector[i])] for i in range(n)]
    for col in range(n):
        pivot=max(range(col,n), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-10: return None
        aug[col],aug[pivot]=aug[pivot],aug[col]
        scale=aug[col][col]; aug[col]=[value/scale for value in aug[col]]
        for row in range(n):
            if row == col: continue
            scale=aug[row][col]
            aug[row]=[aug[row][k]-scale*aug[col][k] for k in range(n+1)]
    return [aug[i][-1] for i in range(n)]

def _static_anchor_need(com, anchors):
    """2D 힘·모멘트 평형의 최소-노름 해로 앵커별 상대 필요도를 구한다.

    각 앵커의 미지 접촉력 (Fx, Fy)을 두고 ΣF=(0,-1), Στ_COM=0을 푼다.
    접촉력이 여러 방식으로 분배될 수 있으므로, 그중 전체 힘 제곱합이 가장 작은
    해를 대표 해로 삼는다. 입력 좌표가 픽셀이므로 단위 체중(1.0)만 사용하며,
    결과는 실제 kg이나 센서 힘이 아니라 상대 필요도다.
    """
    items=list(anchors.items())
    # 한 점 접촉만으로는 COM 기준 돌림힘을 상쇄할 수 없으므로 지지 배분을 만들지 않는다.
    if com is None or len(items) < 2: return {}, {}, None
    # A x = b: x=[Fx1,Fy1,Fx2,Fy2,...], 화면 y축은 아래 방향이다.
    columns=[]
    for _, point in items:
        dx,dy=point[0]-com[0],point[1]-com[1]
        columns.append((1.0,0.0,-dy))
        columns.append((0.0,1.0, dx))
    # minimum ||x|| subject to A x=b: x=A^T (A A^T)^-1 b
    gram=[[sum(columns[k][row]*columns[k][col] for k in range(len(columns))) for col in range(3)] for row in range(3)]
    for i in range(3): gram[i][i]+=1e-8
    target=(0.0,-1.0,0.0)
    multiplier=_solve_linear(gram,target)
    if multiplier is None: return {}, {}, None
    values=[sum(column[row]*multiplier[row] for row in range(3)) for column in columns]
    vectors={}; magnitudes={}
    for index,(limb,_) in enumerate(items):
        fx,fy=values[index*2],values[index*2+1]
        vectors[limb]=(fx,fy); magnitudes[limb]=math.hypot(fx,fy)
    total=sum(magnitudes.values())
    support={limb:(100.0*value/total if total else 0.0) for limb,value in magnitudes.items()}
    # 수치해가 평형을 얼마나 만족하는지(0에 가까울수록 좋음)를 기록한다.
    residual=[sum(columns[k][row]*values[k] for k in range(len(columns)))-target[row] for row in range(3)]
    return support, vectors, math.sqrt(sum(value*value for value in residual))

def compute_frame(frame, p2, p3, contacts, holds, weights=None, body_mass_kg=DEFAULT_BODY_MASS_KG):
    """접촉 확정 앵커만으로 계산하는 2D 정적 평형 기반 상대 필요도."""
    com3=_com(p3,{}) if p3 else None; com2=_com({},p2) if p2 else None; anchors={}
    for limb,contact in contacts.items():
        point=holds.get(contact.get("hold_id"))
        if point is not None: anchors[limb]=point
    support, vectors, residual=_static_anchor_need(com2,anchors)
    hand=sum(support.get(x,0) for x in ("LH","RH")); foot=sum(support.get(x,0) for x in ("LF","RF"))
    support_pts=list(anchors.values())
    hull=_hull(support_pts)
    stable=None; margin=None
    if com2 and len(hull)>=3:
        stable=_inside(com2,hull); margin=_edge_distance(com2,hull)
    return {"frame_index":frame,"active_contacts":contacts,"support_pct":support,"hand_support_pct":hand,"foot_support_pct":foot,
            "support_method":"2D static equilibrium, minimum-norm anchor-force allocation; contact scores are excluded","anchor_force_unit_vectors":{key:[round(value[0],6),round(value[1],6)] for key,value in vectors.items()},"equilibrium_residual":residual,"reference_body_mass_kg":body_mass_kg,"com_3d":com3,"com_2d":com2,"support_polygon":hull,
            "stability":{"available":stable is not None,"com_inside_polygon":stable,"edge_margin_px":margin,"contact_count":len(support_pts),
                         "method":"2D hold-centre support polygon + projected body COM; not 3D force stability"}}

def analyze_output(output_dir, weights=None, body_mass_kg=DEFAULT_BODY_MASS_KG):
    out=Path(output_dir); contact=out/"hold_usage"/"hold_usage_prediction_learned.json"
    raw,fps,contact_at=_load_contacts(contact); holds=_load_holds(out/"holdmap"/"hold_map.json")
    rows=[]; heat=defaultdict(float); count=defaultdict(int)
    for path in sorted((out/"coordinates").glob("frame_*.csv")):
        frame=int(path.stem.rsplit("_",1)[1]); p2,p3=_points(path); result=compute_frame(frame,p2,p3,contact_at(frame),holds,weights,body_mass_kg)
        result["timestamp_s"]=round(frame/fps,6); rows.append(result)
        for limb,pct in result["support_pct"].items():
            hid=result["active_contacts"][limb].get("hold_id");
            if hid: heat[hid]+=pct; count[hid]+=1
    # 유효한(2개 이상 앵커) 표본만 평균낸다. 그렇지 않으면 네 사지 합이 100%가 아닌
    # 수치가 되어 상대 필요도라는 뜻이 흐려진다.
    n_bins=24; n_frames=max(int(raw.get("frame_count") or 0), max((r["frame_index"] for r in rows), default=0)+1, 1)
    bins={limb:[[] for _ in range(n_bins)] for limb in MHR70}
    for row in rows:
        b=min(n_bins-1, int(row["frame_index"] * n_bins / n_frames))
        if row["support_pct"]:
            for limb in MHR70: bins[limb][b].append(row["support_pct"].get(limb, 0.0))
    limb_heatmap={limb:[round(sum(x)/len(x),3) if x else 0.0 for x in values] for limb,values in bins.items()}
    upper_bins=[]; lower_bins=[]
    for i in range(n_bins):
        upper_bins.append(round(limb_heatmap['LH'][i]+limb_heatmap['RH'][i],3))
        lower_bins.append(round(limb_heatmap['LF'][i]+limb_heatmap['RF'][i],3))
    # 상체 의존이 65% 이상인 연속 구간 중 1초 이상만 피드백 후보로 남긴다.
    threshold=65.0; minimum_s=1.0; high=[]; start=None; values_high=[]; last_t=None
    def finish(end_t):
        nonlocal start, values_high
        if start is not None and end_t-start >= minimum_s:
            mean=sum(values_high)/len(values_high)
            high.append({"start_s":round(start,3),"end_s":round(end_t,3),"duration_s":round(end_t-start,3),"upper_mean_pct":round(mean,2),"lower_mean_pct":round(100-mean,2)})
        start=None; values_high=[]
    for row in rows:
        upper=row['hand_support_pct']; t=row['timestamp_s']
        if upper >= threshold:
            if start is None: start=t
            values_high.append(upper)
        elif start is not None:
            finish(last_t if last_t is not None else t)
        last_t=t
    if start is not None: finish(last_t if last_t is not None else start)
    # 1) 좌우 비대칭: 전체 pose 표본에서의 평균 상대 지지와 접촉 이벤트 누적시간.
    mean_support={limb:round(sum(r["support_pct"].get(limb,0.0) for r in rows)/max(1,len(rows)),3) for limb in MHR70}
    duration={limb:0.0 for limb in MHR70}; transitions={limb:0 for limb in MHR70}
    for event in raw.get("events",[]):
        limb=str(event.get("limb",""));
        if limb in duration:
            duration[limb]+=max(0,int(event["end_frame"])-int(event["start_frame"])+1)/fps
            transitions[limb]+=1
    # 첫 접촉도 하나의 이벤트지만, '전환'은 첫 이벤트 뒤의 홀드 사용 시작만 센다.
    transition_count={limb:max(0,count-1) for limb,count in transitions.items()}
    # 3) 정지 구간: 2D COM이 25 px/s 이하인 인접 pose 표본. 절대 수행평가가 아닌 영상 내 저속 구간이다.
    still_threshold=25.0; still_segments=[]; active_start=None; valid_time=still_time=0.0
    for a,b in zip(rows,rows[1:]):
        dt=b["timestamp_s"]-a["timestamp_s"]; ca,cb=a.get("com_2d"),b.get("com_2d")
        speed=None if not ca or not cb or dt<=0 else math.hypot(cb[0]-ca[0],cb[1]-ca[1])/dt
        is_still=speed is not None and speed<=still_threshold
        if speed is not None: valid_time+=dt
        if is_still:
            still_time+=dt
            if active_start is None: active_start=a["timestamp_s"]
        elif active_start is not None:
            still_segments.append((active_start,a["timestamp_s"])); active_start=None
    if active_start is not None and rows: still_segments.append((active_start,rows[-1]["timestamp_s"]))
    longest=max((end-start for start,end in still_segments),default=0.0)
    stability=[r["stability"]["com_inside_polygon"] for r in rows if r["stability"]["available"]]
    summary={
        "asymmetry":{"mean_support_pct":mean_support,"hand_left_right_gap_pct":round(abs(mean_support["LH"]-mean_support["RH"]),3),"foot_left_right_gap_pct":round(abs(mean_support["LF"]-mean_support["RF"]),3),"contact_duration_s":{k:round(v,3) for k,v in duration.items()}},
        "contact_transitions":{"by_limb":transition_count,"total":sum(transition_count.values()),"per_min":round(60*sum(transition_count.values())/max(n_frames/fps,1e-9),3)},
        "stillness":{"com_speed_threshold_px_s":still_threshold,"still_ratio":round(still_time/valid_time,4) if valid_time else None,"longest_still_s":round(longest,3),"stable_polygon_ratio":round(sum(x is True for x in stability)/len(stability),4) if stability else None}
    }
    return {"schema_version":"1.3","video_name":raw.get("video_name",out.name),"fps":fps,"reference_body_mass_kg":body_mass_kg,"segment_mass_pct":SEGMENT_MASS_PCT,
            "limitations":["Relative anchor necessity from 2D static equilibrium, not measured force or load.","Minimum-norm allocation does not model hold orientation, friction, or dynamic motion.","Stability uses 2D hold centres; 3D hold calibration is unavailable."],"frames":rows,
            "upper_lower_heatmap":{"bin_count":n_bins,"duration_s":round(n_frames/fps,3),"upper_values":upper_bins,"lower_values":lower_bins,"upper_threshold_pct":threshold,"minimum_duration_s":minimum_s,"high_upper_dependence_intervals":high},"feedback_summary":summary,
            "hold_support_summary":[{"hold_id":k,"mean_support_pct":round(heat[k]/count[k],3),"samples":count[k]} for k in sorted(heat)]}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True,help="output/<video> folder"); ap.add_argument("--output")
    ap.add_argument("--weights",help="Deprecated: no longer used; retained for command compatibility."); ap.add_argument("--body-mass-kg",type=float,default=DEFAULT_BODY_MASS_KG); a=ap.parse_args()
    result=analyze_output(a.input,json.loads(a.weights) if a.weights else None,a.body_mass_kg)
    target=Path(a.output) if a.output else Path(a.input)/"physical_hold_usage"/"physical_hold_usage.json"; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8"); print(target)
if __name__=="__main__": main()
