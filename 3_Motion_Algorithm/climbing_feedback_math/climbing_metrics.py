"""2D projected climbing metrics, Python >=3.10, standard library only.

Input contract is explicit: MHR70, standard OpenPose BODY_25, or named joints.
Coordinates must be original-image xy (no crop/body-relative coordinates).
This module computes observations, NOT force, contact, or coaching correctness.

[11/17 추가] (최강 / Claude) 3D 관절 각도 경로와 무릎 각도.
  - compute_frame(..., points3d=N x 3) 을 주면 팔꿈치·무릎·어깨-몸통 각도와 팔 뻗음 비율을 3D 관절로 계산한다.
    몸통 기울기는 화면 기준 지표라 계속 2D 로 계산한다. 각 지표의 'basis' 에 실제로 쓴 기준 '3D' / '2D' 를 적는다.
  - [11/17 수정, 아스트라 검토] 2D 로 계산한 관절 지표의 warnings:
      points3d 를 줬지만 해당 관절의 3D 가 없을 때  -> '2d_projected_fallback'
      points3d 자체를 주지 않았을 때                 -> '2d_projected_only'
    (첫 판 설명은 두 경우 모두 'fallback' 경고가 남는다고 했지만, 실제로는 첫 경우에만 남았다)
  - [11/17 수정, 아스트라 검토] 양팔 평균(arm_extension_mean_pct)은 두 팔의 기준이 같을 때만 계산한다.
    기준이 섞이면 값 없음, reasons 에 'mixed_basis'. (첫 판은 3D·2D 를 섞어 평균했다)
  - [11/17 추가, 아스트라 검토] 결과에 'basis_counts' = {'3D': n, '2D': m} (관절 지표 8개 중 값이 나온 것만 셈).
    'dimension' 도 실제 기준으로 정한다: 모두 3D -> '3D_joint_angles+2D_lean', 섞임 -> 'mixed_3D_2D+2D_lean', 3D 없음 -> '2D_projected'.
  - 근거: AscendMotion 학습 28개 시퀀스(정답 3D)에서 SAM 3D Body 출력으로 비교. 시퀀스 평균 오차(2D - 3D)
    팔꿈치 +6.2~12.4도, 무릎 +8.6~17.4도, 어깨-몸통 +10.1~18.5도, 팔 뻗음 +2.6~4.5%p, 28개 중 26~28개에서 3D 가 작음.
    Claude_Cowork/results/angle_2d3d_1117/report_1117.txt (코드 codes_1117/angle/angle_2d3d_1117.py)
  - 3D 좌표는 SAM 3D Body pred_keypoints_3d (시스템 CSV 의 keypoint_3d). 관절 각도는 회전·이동·축 반전과 무관하므로 정렬하지 않는다.
  - 무릎 = Angle(골반, 무릎, 발목). MHR70 무릎 11·12, 발목 13·14 (sam_3d_body/metadata/mhr70.py 로 확인).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from collections.abc import Mapping
from math import acos, atan2, degrees, hypot, isfinite
from statistics import median
import argparse
import json

MHR70 = {
    'left_shoulder': 5, 'right_shoulder': 6,
    'left_elbow': 7, 'right_elbow': 8,
    'left_wrist': 62, 'right_wrist': 41,
    'left_hip': 9, 'right_hip': 10,
    'left_knee': 11, 'right_knee': 12, 'left_ankle': 13, 'right_ankle': 14,   # [11/17 추가]
}
# Standard OpenPose BODY_25; verify your teammate's conversion order.
BODY25 = {
    'left_shoulder': 5, 'right_shoulder': 2,
    'left_elbow': 6, 'right_elbow': 3,
    'left_wrist': 7, 'right_wrist': 4,
    'left_hip': 12, 'right_hip': 9,
    'left_knee': 13, 'right_knee': 10, 'left_ankle': 14, 'right_ankle': 11,   # [11/17 추가]
}
LAYOUTS = {'mhr70': (MHR70, 70), 'body25': (BODY25, 25)}

@dataclass(frozen=True)
class Config:
    # None means confidence is not filtered, NOT that confidence equals 1.
    min_confidence: float | None = None
    require_confidence: bool = False
    # 1e-6 only rejects numerical degeneracy; NOT a calibrated quality threshold.
    min_segment_px: float = 1e-6

    def validate(self):
        if not isfinite(self.min_segment_px) or self.min_segment_px <= 0:
            raise ValueError('min_segment_px must be finite and > 0')
        if self.min_confidence is not None and not (0 <= self.min_confidence <= 1):
            raise ValueError('min_confidence must be None or in [0, 1]')


def _value(value, unit, reasons=(), warnings=(), basis='2D'):
    return {'value': value, 'unit': unit,
            'status': 'valid' if value is not None else 'unavailable',
            'reasons': list(reasons), 'warnings': list(warnings),
            'basis': basis}   # [11/17 추가] '3D' 또는 '2D'


# [11/17 추가] 3D (또는 임의 차원) 거리·각도
def _norm(u):
    return sum(x * x for x in u) ** 0.5


def _distance_nd(a, b):
    return _norm([x - y for x, y in zip(a, b)])


def _angle_nd(a, b, c):
    u = [x - y for x, y in zip(a, b)]; v = [x - y for x, y in zip(c, b)]
    nu = _norm(u); nv = _norm(v)
    cosine = sum((x / nu) * (y / nv) for x, y in zip(u, v))
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _distance(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


def _angle(a, b, c):
    u=(a[0]-b[0], a[1]-b[1]); v=(c[0]-b[0], c[1]-b[1])
    # Normalize separately to avoid squaring pixel magnitudes.
    nu=hypot(*u); nv=hypot(*v)
    cosine=(u[0]/nu)*(v[0]/nv)+(u[1]/nu)*(v[1]/nv)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def compute_frame(points, *, layout, coordinate_space='pixel', image_size=None,
                  y_axis='down', confidence=None, config=None, points3d=None):
    """Return a JSON-serializable dict of 2D observations.

    points: N x 2 array/list for mhr70/body25; {name: [x,y]} for named.
            Use None or nonfinite xy for an unavailable point.
    confidence: optional N scores / {name: score}, separate from xy.
    image_size: (width,height), REQUIRED for normalized xy.
    y_axis: down (image coordinates) or up; sign of lean is SCREEN right +.
    No detection, tracking, filtering, interpolation or inferred contact occurs.
    N x 3 arrays are rejected: z and confidence must never be silently confused.
    [11/17 추가] points3d: points 와 같은 형식(N x 3 또는 {name: [x,y,z]})의 3D 관절. 주면 관절 각도·팔 뻗음은 3D 로 계산.
    """
    cfg=config or Config(); cfg.validate()
    if y_axis not in ('down','up'):
        raise ValueError('y_axis must be down or up')
    if coordinate_space not in ('pixel','normalized'):
        raise ValueError('Only original-image pixel/normalized XY is supported; no 3D.')
    sx=sy=1.
    if coordinate_space=='normalized':
        if image_size is None or len(image_size)!=2:
            raise ValueError('normalized XY requires image_size=(width,height)')
        sx,sy=map(float,image_size)
        if not all(isfinite(v) and v>0 for v in (sx,sy)):
            raise ValueError('image width/height must be finite and positive')
    if layout=='named':
        if not isinstance(points,Mapping): raise ValueError('named requires a mapping')
        if confidence is not None and not isinstance(confidence,Mapping):
            raise ValueError('named confidence requires a mapping')
        mapping={name:name for name in MHR70}
        get=lambda source,key: source.get(key)
    elif layout in LAYOUTS:
        mapping,n=LAYOUTS[layout]
        if isinstance(points,Mapping) or len(points)!=n:
            raise ValueError(f'{layout} requires exactly {n} joints')
        if confidence is not None and len(confidence)!=n:
            raise ValueError('confidence length does not match layout')
        get=lambda source,key: source[key]
    else:
        raise ValueError('layout must be mhr70, body25, or named')
    coords={}; bad={}; unscored=set()
    for name,key in mapping.items():
        p=get(points,key)
        if p is None:
            bad[name]='missing_coordinate'; continue
        if len(p)!=2:
            raise ValueError(f'{name}: expected XY only; separate Z/confidence explicitly')
        try: x,y=float(p[0])*sx,float(p[1])*sy
        except (TypeError,ValueError):
            bad[name]='invalid_coordinate'; continue
        if not all(isfinite(v) for v in (x,y)):
            bad[name]='nonfinite_coordinate'; continue
        c=get(confidence,key) if confidence is not None else None
        if c is None:
            unscored.add(name)
            if cfg.require_confidence or cfg.min_confidence is not None:
                bad[name]='missing_confidence'; continue
        else:
            try: c=float(c)
            except (TypeError,ValueError):
                bad[name]='invalid_confidence'; continue
            if not isfinite(c) or not 0<=c<=1:
                bad[name]='invalid_confidence'; continue
            if cfg.min_confidence is not None and c<cfg.min_confidence:
                bad[name]='low_confidence'; continue
        coords[name]=(x,y)

    # [11/17 추가] 3D 관절 읽기. confidence 로 제외된 관절은 3D 에서도 제외한다
    coords3={}
    if points3d is not None:
        if layout=='named':
            if not isinstance(points3d,Mapping): raise ValueError('named points3d requires a mapping')
        elif isinstance(points3d,Mapping) or len(points3d)!=LAYOUTS[layout][1]:
            raise ValueError(f'{layout} points3d requires exactly {LAYOUTS[layout][1]} joints')
        for name,key in mapping.items():
            p=get(points3d,key)
            if p is None or name in bad: continue
            if len(p)!=3:
                raise ValueError(f'{name}: points3d expects XYZ')
            try: q=tuple(float(v) for v in p)
            except (TypeError,ValueError): continue
            if all(isfinite(v) for v in q): coords3[name]=q

    def check(names):
        reasons=[f'{name}:{bad[name]}' for name in names if name in bad]
        warnings=['confidence_not_provided'] if any(name in unscored for name in names) else []
        return reasons,warnings

    # [11/17 추가] 3D 를 쓸 수 있으면 3D, 아니면 2D (basis 와 warnings 에 기록)
    def pick(names):
        if points3d is not None and all(name in coords3 for name in names):
            return [coords3[name] for name in names],'3D',[],[]
        reasons,warnings=check(names)
        warnings=warnings+(['2d_projected_fallback'] if points3d is not None else ['2d_projected_only'])   # [11/17 수정, 아스트라 검토]
        return ([coords[name] for name in names] if not reasons else None),'2D',reasons,warnings

    metrics={}
    for side in ('left','right'):
        S,E,W,H,K,A=[f'{side}_{part}' for part in ('shoulder','elbow','wrist','hip','knee','ankle')]
        for kind,names in [('elbow',(S,E,W)),('shoulder',(E,S,H)),('knee',(H,K,A))]:   # [11/17 수정] 무릎 추가
            pts,basis,reasons,warnings=pick(names); val=None
            if pts is not None:
                a,b,c=pts
                if min(_distance_nd(a,b),_distance_nd(c,b))<=cfg.min_segment_px:
                    reasons.append('short_projected_segment' if basis=='2D' else 'short_3d_segment')
                else: val=_angle_nd(a,b,c)
            metrics[f'{side}_{kind}_deg']=_value(val,'deg',reasons,warnings,basis)
        names=(S,E,W); pts,basis,reasons,warnings=pick(names); val=None
        if pts is not None:
            s,e,w=pts
            a,b=_distance_nd(s,e),_distance_nd(e,w)
            if min(a,b)<=cfg.min_segment_px:
                reasons.append('short_projected_segment' if basis=='2D' else 'short_3d_segment')
            else: val=max(0.,min(100.,100.*_distance_nd(s,w)/(a+b)))
        metrics[f'{side}_arm_extension_pct']=_value(val,'%',reasons,warnings,basis)

    arms=[metrics[f'{side}_arm_extension_pct'] for side in ('left','right')]
    val=sum(m['value'] for m in arms)/2 if all(m['value'] is not None for m in arms) else None
    # [11/17 수정, 아스트라 검토] 두 팔의 계산 기준(3D/2D)이 다르면 평균하지 않는다
    mixed=val is not None and arms[0]['basis']!=arms[1]['basis']
    if mixed: val=None
    metrics['arm_extension_mean_pct']=_value(val,'%',
        ['mixed_basis'] if mixed else ([] if val is not None else ['both_arms_required']),
        sorted(set(w for m in arms for w in m['warnings'])),
        arms[0]['basis'] if not mixed else 'mixed')
    names=('left_shoulder','right_shoulder','left_hip','right_hip')
    reasons,warnings=check(names); signed=None
    if not reasons:
        sl,sr,hl,hr=[coords[name] for name in names]
        sc=((sl[0]+sr[0])/2,(sl[1]+sr[1])/2)
        hc=((hl[0]+hr[0])/2,(hl[1]+hr[1])/2)
        dx=sc[0]-hc[0]; dy=sc[1]-hc[1]
        up=-dy if y_axis=='down' else dy
        if hypot(dx,up)<=cfg.min_segment_px: reasons.append('short_projected_torso')
        else: signed=degrees(atan2(dx,up))
    metrics['body_lean_signed_deg']=_value(signed,'deg',reasons,warnings)
    metrics['body_lean_abs_deg']=_value(abs(signed) if signed is not None else None,'deg',reasons,warnings)
    # [11/17 추가, 아스트라 검토] 관절 지표 8개 중 값이 나온 것의 실제 계산 기준 집계
    joint_keys=[f'{sd}_{k}' for sd in ('left','right') for k in ('elbow_deg','shoulder_deg','knee_deg','arm_extension_pct')]
    basis_counts={'3D':0,'2D':0}
    for k in joint_keys:
        if metrics[k]['value'] is not None: basis_counts[metrics[k]['basis']]+=1
    dimension=('3D_joint_angles+2D_lean' if basis_counts['3D'] and not basis_counts['2D'] else
               'mixed_3D_2D+2D_lean' if basis_counts['3D'] else '2D_projected')
    return {'schema_version':'1.1',   # [11/17 수정] 1.0 -> 1.1 (3D 경로, 무릎)
            'dimension':dimension,'basis_counts':basis_counts,'layout':layout,   # [11/17 수정, 아스트라 검토] 실제 기준으로
            'coordinate_space':coordinate_space,'image_size':list(image_size) if image_size is not None else None,
            'y_axis':y_axis,'config':asdict(cfg),
            'metrics':metrics,'coaching_verdict':None,
            'limitations':['No force/contact/skill assessment.',
                           'Screen-relative lean is not hip-to-wall distance or yaw.',
                           'No calibrated per-frame uncertainty is available.',
                           '[11/17] 3D angles come from monocular 3D joints; occluded joints still return values.']}


def analyze_sequence(frames, **kwargs):
    """No resampling: retain actual timestamps. Frame counts, not time ratios.

    frames: [{'time_s':float,'points':...,'confidence':...}, ...]
    kwargs: compute_frame options; confidence supplied per frame.
    """
    if 'confidence' in kwargs: raise ValueError('Supply confidence per frame')
    out=[]; previous=None
    for frame in frames:
        t=float(frame['time_s'])
        if not isfinite(t) or t<0 or (previous is not None and t<=previous):
            raise ValueError('time_s must be finite, nonnegative, strictly increasing')
        previous=t
        result=compute_frame(frame['points'],confidence=frame.get('confidence'),
                             points3d=frame.get('points3d'),**kwargs)   # [11/17 수정] points3d 전달
        result['time_s']=t; out.append(result)
    if not out: raise ValueError('At least one frame is required')
    summary={}
    for key in out[0]['metrics']:
        values=[f['metrics'][key]['value'] for f in out if f['metrics'][key]['value'] is not None]
        # Signed angles wrap at +-180. Do not use a linear median for these.
        summary[key]={'valid_frames':len(values),'total_frames':len(out),
                      'valid_frame_ratio':len(values)/len(out),
                      'median':median(values) if values and key!='body_lean_signed_deg' else None}
    return {'frames':out,'summary':summary,
            'note':'Frame-count summary, not duration weighted; no interpolation/smoothing.'}


def bent_intervals(sequence, *, side, threshold_deg, min_duration_s, max_gap_s):
    """Optional observation rule, with explicit caller-calibrated parameters.
    Both interval endpoints must be below threshold. No bridging of gaps/unknowns.
    This is not a normal/abnormal verdict and is not restricted to pelvis pauses.
    """
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    if not all(isfinite(v) for v in (threshold_deg,min_duration_s,max_gap_s)):
        raise ValueError('Thresholds must be finite')
    if not (0<threshold_deg<180 and min_duration_s>=0 and max_gap_s>0):
        raise ValueError('Invalid angle/time thresholds')
    frames=sequence['frames']; key=f'{side}_elbow_deg'
    eligible=0.; events=[]; start=end=None
    def finish():
        if start is not None and end-start+1e-12>=min_duration_s:
            events.append({'start_s':start,'end_s':end,'duration_s':end-start})
    for a,b in zip(frames,frames[1:]):
        dt=b['time_s']-a['time_s']
        if dt<=0: raise ValueError('Non-increasing timestamps')
        x=a['metrics'][key]['value']; y=b['metrics'][key]['value']
        valid=dt<=max_gap_s and x is not None and y is not None
        if valid: eligible+=dt
        active=valid and x<threshold_deg and y<threshold_deg
        if active:
            if start is None: start=a['time_s']
            end=b['time_s']
        else:
            finish(); start=end=None
    finish()
    duration=sum(e['duration_s'] for e in events)
    return {'side':side,'threshold_deg':threshold_deg,
            'min_duration_s':min_duration_s,'max_gap_s':max_gap_s,
            'events':events,'eligible_time_s':eligible,'bent_time_s':duration,
            'bent_ratio':duration/eligible if eligible else None,
            'coaching_verdict':None,
            'meaning':'Duration below the supplied projected-elbow threshold; not force/fatigue.'}


def demo_points():
    # Synthetic geometry with analytical answers, NOT a climbing recording.
    return {'left_shoulder':[100,100],'right_shoulder':[300,100],
            'left_elbow':[100,200],'right_elbow':[300,200],
            'left_wrist':[200,200],'right_wrist':[300,300],
            'left_hip':[100,300],'right_hip':[300,300],
            # [11/17 추가] 무릎 테스트용: 왼쪽 무릎 90도, 오른쪽 무릎 180도
            'left_knee':[100,400],'right_knee':[300,400],
            'left_ankle':[200,400],'right_ankle':[300,500]}


def main():
    parser=argparse.ArgumentParser(description='2D climbing metrics; no GUI or AI model')
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo',action='store_true')
    source.add_argument('--input',help='JSON with layout, frames and coordinate metadata')
    parser.add_argument('--output',help='Optional result JSON path')
    args=parser.parse_args()
    try:
        if args.demo:
            result=compute_frame(demo_points(),layout='named')
            result['synthetic_demo']=True
        else:
            with open(args.input,encoding='utf-8-sig') as f: data=json.load(f)
            result=analyze_sequence(data['frames'],layout=data['layout'],
                coordinate_space=data.get('coordinate_space','pixel'),
                image_size=data.get('image_size'),y_axis=data.get('y_axis','down'),
                config=Config(**data.get('config',{})))
            result['synthetic_demo']=bool(data.get('synthetic_demo',False))
        text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if args.output:
            with open(args.output,'w',encoding='utf-8') as f: f.write(text+'\n')
        else: print(text)
    except (ValueError,TypeError,KeyError,OSError) as e:
        parser.exit(2,f'Input error: {e}\n')

if __name__=='__main__': main()