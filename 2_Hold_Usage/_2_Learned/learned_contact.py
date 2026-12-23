#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, csv, json, glob, pickle, argparse, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, 'models', 'gbdt_seed0_all.pkl')
DEFAULT_INFO = os.path.join(HERE, 'models', 'model_info.json')

LIMBS = ['lh', 'rh', 'lf', 'rf']                      # 내부 순서 (실험과 같음)
OUT_LIMB = dict(lh='LH', rh='RH', lf='LF', rf='RF')    # 출력 이름 (기준선 hold_usage_prediction.json 과 같음)
# MHR70 -> 실험에서 쓴 BODY-25 점 (codes_1007/video_demo_v2.py 의 B25 표에서 필요한 것만). 8번(골반 중심)은 MHR70 9, 10 의 평균
B25_FROM_MHR = {1: 69, 4: 41, 7: 62, 19: 15, 21: 17, 22: 18, 24: 20}
B25 = dict(lh=7, rh=4, lf=19, rf=22); HEEL = dict(lf=21, rf=24)
TIP = dict(lh=[42, 46, 50, 54, 58], rh=[21, 25, 29, 33, 37])          # MHR70 손가락 끝
FEAT_NAMES = ['d', 'd_box', 'd_2nd', 'rule_s', 'rel_x', 'rel_y', 'log_area', 'speed', 'vx', 'vy', 'approach', 'is_hand', 'n_near', 'rank', 'valid']
# 학습·평가 때 고정한 설정 (results/final_1117/lock_1117.json 의 cond, pp_fixed_1117.json 의 gbdt P2). model_info.json 이 있으면 그 값을 쓴다
DEFAULT_COND = dict(R=0.5, K=2, win=1.0, dt=0.08, tau_torso=0.31, max_d_torso=2.0)
DEFAULT_PP = dict(smooth=0.2, enter=0.4, exit=0.15, gap=1.0, dwell=0.8)


# ================================================================ 1. 입력 읽기
def b25_from_mhr70(K70):
    """(P,70,2) -> (P,25,2) float32. 실험 pose.npz 의 kp2d_b25 와 같은 계산 (float32 에서 골반 중심 평균). 쓰지 않는 점은 NaN"""
    K70 = np.asarray(K70, np.float32); out = np.full(K70.shape[:1] + (25, 2), np.nan, np.float32)
    for b, m in B25_FROM_MHR.items():
        out[:, b] = K70[:, m]
    out[:, 8] = (K70[:, 9] + K70[:, 10]) / 2
    return out


def load_system_output(video_dir, person_index=0):
    """시스템 출력 폴더 -> dict(kp70 (P,70,2), frame_index (P,), n_frames, fps, ids, boxes (N,4), masks [ (x0,y0,bool) | None ], name)"""
    meta = json.load(open(os.path.join(video_dir, 'metadata.json'), encoding='utf-8'))
    fps = float(meta['source_fps']); n = int(meta['total_frames'])
    frames = {}
    for p in sorted(glob.glob(os.path.join(video_dir, 'coordinates', 'frame_*.csv'))):
        with open(p, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r.get('data_type') != 'keypoint_2d' or int(r['person_index']) != person_index:
                    continue
                t = int(r['frame_index']); k = int(r['point_index'])
                if 0 <= k < 70:
                    frames.setdefault(t, np.full((70, 2), np.nan))[k] = (float(r['x']), float(r['y']))
    idx = np.array(sorted(frames), int)
    kp70 = np.stack([frames[t] for t in idx]) if len(idx) else np.zeros((0, 70, 2))
    ok = np.isfinite(kp70).all((1, 2)) if len(idx) else np.zeros(0, bool)     # 70점이 다 있는 프레임만 (실험의 ok 와 같은 역할)
    ids, boxes, masks = load_holdmap(os.path.join(video_dir, 'holdmap'))
    return dict(kp70=kp70[ok], frame_index=idx[ok], n_frames=n, fps=fps, ids=ids, boxes=boxes, masks=masks,
                name=os.path.basename(os.path.normpath(video_dir)), pose_stride=int(meta.get('frame_stride', 1)))


def load_holdmap(holdmap_dir):
    """hold_map.json + masks/<id>.png (원본 영상 크기 흑백) -> ids, 박스 (N,4) x1y1x2y2, 마스크 목록 (x0, y0, bool 잘라낸 배열) 또는 None"""
    d = json.load(open(os.path.join(holdmap_dir, 'hold_map.json'), encoding='utf-8'))
    ids, boxes, masks = [], [], []
    for h in d.get('holds', []):
        hid = str(h['id']); ids.append(hid); boxes.append([float(v) for v in h['bbox'][:4]])
        mp = os.path.join(holdmap_dir, h.get('mask') or os.path.join('masks', hid + '.png'))
        masks.append(read_mask_png(mp) if os.path.exists(mp) else None)
    return ids, np.asarray(boxes, float).reshape(-1, 4), masks


def read_mask_png(path):
    import cv2
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    return crop_mask(m > 0)


def crop_mask(full):
    """원본 크기 0/1 -> (x0, y0, 마스크 픽셀을 꼭 맞게 감싼 bool 배열). 빈 마스크는 None (박스 거리로 대체)"""
    ys, xs = np.where(full)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return (int(x0), int(y0), full[y0:y1 + 1, x0:x1 + 1].astype(bool))


def load_mask_npz(path, ids):
    """실험용 마스크 npz (results/gt_masks_*/<영상>_holdMasks.npz: ids, rect, bits, off) -> ids 순서 목록. contact.load_hold_masks 와 같음"""
    d = np.load(path, allow_pickle=False); by_id = {}
    for i, hid in enumerate(d['ids']):
        x0, y0, w, h = [int(v) for v in d['rect'][i]]
        if w <= 0 or h <= 0:
            continue
        bits = d['bits'][d['off'][i]:d['off'][i + 1]]
        by_id[str(hid)] = (x0, y0, np.unpackbits(bits, count=w * h).reshape(h, w).astype(bool))
    return [by_id.get(str(h)) for h in ids]


# ================================================================ 2. 기하 계산 (contact.py 그대로)
def fill_frames(kp, frame_index, n_frames, stride=None):
    """처리한 프레임의 좌표를 전체 프레임으로 직선 보간. 간격이 처리 간격의 2배를 넘는 구간(사람 놓침)은 비워 둔다"""
    out = np.full((n_frames,) + kp.shape[1:], np.nan)
    if len(frame_index) == 0:
        return out
    if stride is None:
        stride = int(np.median(np.diff(frame_index))) if len(frame_index) > 1 else 1
    t = np.arange(n_frames); flat = kp.reshape(len(kp), -1); o = out.reshape(n_frames, -1)
    for c in range(flat.shape[1]):
        o[:, c] = np.interp(t, frame_index, flat[:, c], left=np.nan, right=np.nan)
    for a, b in zip(frame_index[:-1], frame_index[1:]):
        if b - a > 2 * stride:
            out[a + 1:b] = np.nan
    out[frame_index] = kp
    return out


def hold_distance(x, y, B, masks=None, margin=60):
    """손발 점 (n,) -> 홀드별 거리 (n, 홀드 수). 마스크가 있는 홀드는 마스크까지, 없는 홀드는 박스까지"""
    x, y = np.asarray(x, float), np.asarray(y, float); B = np.asarray(B, float).reshape(-1, 4)
    dx = np.maximum(np.maximum(B[None, :, 0] - x[:, None], 0), x[:, None] - B[None, :, 2])
    dy = np.maximum(np.maximum(B[None, :, 1] - y[:, None], 0), y[:, None] - B[None, :, 3])
    D = np.hypot(dx, dy)
    if not masks:
        return D
    import cv2
    ok = np.isfinite(x) & np.isfinite(y); xf, yf = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
    for j, m in enumerate(masks):
        if m is None:
            continue
        x0, y0, M = m; h, w = M.shape; X0, Y0 = x0 - margin, y0 - margin
        reg = np.ones((h + 2 * margin, w + 2 * margin), np.uint8); reg[margin:margin + h, margin:margin + w][M] = 0
        dt = cv2.distanceTransform(reg, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        xi, yi = xf - X0, yf - Y0; inside = (xi >= 0) & (yi >= 0) & (xi < reg.shape[1]) & (yi < reg.shape[0])
        v = np.full(len(xi), float(margin) + 1.0); v[inside] = dt[yi[inside], xi[inside]]
        col = np.full(len(x), np.nan); col[ok] = v; D[:, j] = col
    return D


def build_geometry(kp70, frame_index, n, fps, ids, boxes, masks, kp_b25=None, cond=None):
    """tf_common.build_cache 와 같은 계산 (정답·라벨 관련 항목은 뺐다). kp_b25 를 주면 그것을 쓰고, 없으면 kp70 에서 만든다"""
    cond = dict(DEFAULT_COND, **(cond or {}))
    kp70 = np.asarray(kp70, np.float32); frame_index = np.asarray(frame_index, int)
    b25 = b25_from_mhr70(kp70) if kp_b25 is None else np.asarray(kp_b25, np.float32)
    K = fill_frames(b25.astype(float), frame_index, n); M = fill_frames(kp70.astype(float)[..., :2], frame_index, n)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        L = float(np.nanmedian(np.linalg.norm(K[:, 1] - K[:, 8], axis=1)))
    if not np.isfinite(L) or L <= 0:
        raise ValueError('몸통 길이를 계산하지 못했습니다 (자세가 없는 영상?)')
    tau = cond['tau_torso'] * L
    G = np.asarray(boxes, float).reshape(-1, 4); margin = int(np.ceil(cond['max_d_torso'] * L)) + 2
    P = np.stack([K[:, B25[k]] for k in LIMBS])
    P2 = np.stack([M[:, TIP[k]].mean(1) if k in TIP else K[:, HEEL[k]] for k in LIMBS])
    D = np.stack([hold_distance(P[i, :, 0], P[i, :, 1], G, masks, margin) for i in range(4)])
    D2 = np.stack([hold_distance(P2[i, :, 0], P2[i, :, 1], G, masks, margin) for i in range(4)])
    DB = np.stack([hold_distance(P[i, :, 0], P[i, :, 1], G, None) for i in range(4)])
    cen = np.array([[m[0] + np.mean(np.where(m[2])[1]), m[1] + np.mean(np.where(m[2])[0])] if m is not None else [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                    for m, b in zip(masks, G)]).reshape(-1, 2)
    area = np.array([float(m[2].sum()) if m is not None else (b[2] - b[0]) * (b[3] - b[1]) for m, b in zip(masks, G)])
    # 실험 캐시와 같은 자료형 (특징 계산 결과가 같도록)
    return dict(n=int(n), fps=float(fps), L=L, tau=float(tau), ids=[str(i) for i in ids], P=P.astype(np.float32), P2=P2.astype(np.float32),
                D=D.astype(np.float32), D2=D2.astype(np.float32), DB=DB.astype(np.float32), cen=cen, area=area,
                n_mask=sum(m is not None for m in masks))


# ================================================================ 3. 특징·후보·창 (tf_common.py 그대로)
def _ma(x, w):
    if w <= 1: return x
    k = np.ones(w) / w; out = np.empty_like(x)
    for j in range(x.shape[1]):
        col = x[:, j]; ok = np.isfinite(col); f = np.where(ok, col, 0.0)
        num = np.convolve(f, k, 'same'); den = np.convolve(ok.astype(float), k, 'same')
        out[:, j] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    return out


def features(c, li):
    n, L, fps = c['n'], c['L'], c['fps']; H = len(c['ids']); w = max(1, int(round(0.2 * fps)))
    P = c['P'][li].astype(float); valid = np.isfinite(P).all(1)
    d = np.where(np.isfinite(c['D'][li]), c['D'][li], 3 * L) / L; db = np.where(np.isfinite(c['DB'][li]), c['DB'][li], 3 * L) / L
    d2 = np.where(np.isfinite(c['D2'][li]), c['D2'][li], 3 * L) / L
    s = np.clip(1 - d * L / c['tau'], 0, 1); s[~valid] = 0
    rel = np.clip((c['cen'][None, :, :] - P[:, None, :]) / L, -3, 3); rel = np.nan_to_num(rel)
    Ps = _ma(P, w); v = np.gradient(Ps, axis=0) * fps / L; v = np.nan_to_num(np.clip(v, -20, 20)); sp = np.hypot(v[:, 0], v[:, 1])
    ds = _ma(np.clip(d, 0, 3), w); appr = np.nan_to_num(np.clip(-np.gradient(ds, axis=0) * fps, -20, 20))
    near = (s > 0).sum(1) / 5.0; rank = np.argsort(np.argsort(d, axis=1), axis=1) / 10.0
    F = np.zeros((n, H, len(FEAT_NAMES)), np.float32)
    F[..., 0] = np.clip(d, 0, 3); F[..., 1] = np.clip(db, 0, 3); F[..., 2] = np.clip(d2, 0, 3); F[..., 3] = s
    F[..., 4:6] = rel; F[..., 6] = np.log1p(c['area'] / L ** 2)[None, :]; F[..., 7] = sp[:, None]; F[..., 8:10] = v[:, None, :]
    F[..., 10] = appr; F[..., 11] = float(LIMBS[li][1] == 'h'); F[..., 12] = near[:, None]; F[..., 13] = np.clip(rank, 0, 1); F[..., 14] = valid[:, None]
    return F


def candidates(c, li, R=1.0, K=4):
    d = c['D'][li] / c['L']; d = np.where(np.isfinite(d), d, np.inf)
    o = np.argsort(d, axis=1)[:, :K]; ok = np.take_along_axis(d, o, 1) <= R
    return np.where(ok, o, -1)


def window_index(n, fps, ts, win=1.0, dt=0.08):
    off = np.arange(-int(round(win / dt)), int(round(win / dt)) + 1) * dt
    return np.clip(np.round(ts[:, None] + off[None, :] * fps).astype(int), 0, n - 1)


def gather(F, cand, idx):
    cm = cand >= 0; cc = np.where(cm, cand, 0)
    X = F[idx[:, :, None], cc[:, None, :]]
    X = np.transpose(X, (0, 2, 1, 3)) * cm[:, :, None, None]
    return X.astype(np.float32), cm


# ================================================================ 4. gbdt (train_eval.py 그대로)
def gb_feats(X, summ):
    Tn = X.shape[2]; c0 = Tn // 2; f = [X[:, :, c0, :].astype(np.float32)]
    if summ and Tn >= 3:
        for h in sorted({max(1, Tn // 4), Tn // 2}):
            W = X[:, :, c0 - h:c0 + h + 1, :].astype(np.float32)
            f += [W[..., 0].mean(2, keepdims=True), W[..., 0].min(2, keepdims=True), W[..., 0].max(2, keepdims=True),
                  W[..., 3].mean(2, keepdims=True), W[..., 3].min(2, keepdims=True), W[..., 3].max(2, keepdims=True),
                  W[..., 7].mean(2, keepdims=True), (W[:, :, -1, 0] - W[:, :, 0, 0])[..., None]]
    return np.concatenate(f, -1)


def pred_gbdt(m, X, cm, summ):
    G = gb_feats(X, summ); p = np.zeros(cm.shape)
    if cm.any(): p[cm] = m.predict_proba(G[cm])[:, 1]
    return p


def predict_scores(c, model, cond=None, summ=True):
    """손발마다 (접촉 점수 conf (n,), 고른 홀드 번호 hsel (n,), 접촉 아님 = -1). train_eval.predict_video 의 gbdt 부분과 같음"""
    cond = dict(DEFAULT_COND, **(cond or {})); out = []
    for li in range(4):
        F = features(c, li).astype(np.float16); cand = candidates(c, li, cond['R'], cond['K'])
        conf = np.zeros(c['n']); hsel = np.full(c['n'], -1); ts = np.where((cand >= 0).any(1))[0]
        for i in range(0, len(ts), 2048):
            t = ts[i:i + 2048]; X, cm = gather(F, cand[t], window_index(c['n'], c['fps'], t, cond['win'], cond['dt']))
            p = pred_gbdt(model, X, cm, summ); conf[t] = p.max(1); j = p.argmax(1)
            hsel[t] = cand[t, j]
        out.append((conf, hsel))
    return out


# ================================================================ 5. 후처리 (contact.py, tf_common.decode 그대로)
def _segs(m):
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return np.where(d == 1)[0], np.where(d == -1)[0] - 1


def temporal(x, w, enter, exit_, gap, dwell):
    if w > 1:
        x = np.convolve(x, np.ones(w) / w, mode='same')
    ev = np.full(len(x), -1, np.int8); ev[x < exit_] = 0; ev[x >= enter] = 1
    idx = np.where(ev >= 0, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    s, e = _segs(ev[idx] == 1)
    if gap > 0 and len(s) > 1:
        keep = np.concatenate([[True], (s[1:] - e[:-1] - 1) > gap])
        s, e = s[keep], np.concatenate([e[:-1][keep[1:]], e[-1:]])
    k = (e - s + 1) >= dwell
    return s[k], e[k], x


def frames_of(sec, fps):
    return max(1, int(round(sec * fps)))


def resolve_overlap(evs, mode, dwell):
    if mode == 'none':
        return list(evs)
    evs = sorted([dict(e) for e in evs], key=lambda e: e['start'])
    for a, b in zip(evs, evs[1:]):
        if b['start'] <= a['end']:
            m = (b['start'] + a['end']) // 2; a['end'], b['start'] = m, m + 1
    evs = [e for e in evs if e['end'] >= e['start']]
    if mode == 'split_dwell':
        evs = [e for e in evs if e['end'] - e['start'] + 1 >= dwell]
    return evs


def decode(conf, hsel, ids, fps, pp, limb):
    """프레임별 접촉 점수와 고른 홀드 -> 이벤트 [(limb, hold_id, start, end, mean_score)]"""
    w = frames_of(pp['smooth'], fps) if pp['smooth'] > 0 else 1
    gap = frames_of(pp['gap'], fps) if pp['gap'] > 0 else 0; dwell = frames_of(pp['dwell'], fps)
    raw, xs_of = [], {}
    for hi in np.unique(hsel[(hsel >= 0) & (conf > 0)]):
        a_, b_, xs = temporal(np.where(hsel == hi, conf, 0.0), w, pp['enter'], pp['exit'], gap, dwell)
        xs_of[int(hi)] = xs; raw += [dict(hi=int(hi), start=int(p), end=int(q)) for p, q in zip(a_, b_)]
    return [(limb, ids[e['hi']], e['start'], e['end'], float(xs_of[e['hi']][e['start']:e['end'] + 1].mean())) for e in resolve_overlap(raw, 'split_dwell', dwell)]


# ================================================================ 6. 전체 실행과 저장
def load_model(path=DEFAULT_MODEL, info_path=DEFAULT_INFO):
    info = json.load(open(info_path, encoding='utf-8')) if info_path and os.path.exists(info_path) else {}
    try:
        import sklearn
        want = info.get('sklearn_version')
        if want and sklearn.__version__ != want:
            print('[경고] scikit-learn %s 에서 학습한 모델을 %s 에서 읽습니다. 결과가 다를 수 있습니다' % (want, sklearn.__version__), file=sys.stderr)
    except ImportError:
        raise SystemExit('scikit-learn 이 없습니다: pip install scikit-learn==%s' % info.get('sklearn_version', ''))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = pickle.load(open(path, 'rb'))
    return model, info


def predict(src, model, info=None, pp=None):
    """src = load_system_output(...) 결과 -> dict(events, conf, hsel, c, pp)"""
    info = info or {}; cond = dict(DEFAULT_COND, **info.get('cond', {})); pp = dict(DEFAULT_PP, **(pp or info.get('pp', {})))
    if len(src['ids']) == 0 or len(src['frame_index']) == 0:
        return dict(events=[], scores=[(np.zeros(src['n_frames']), np.full(src['n_frames'], -1))] * 4, c=None, pp=pp, cond=cond)
    c = build_geometry(src['kp70'], src['frame_index'], src['n_frames'], src['fps'], src['ids'], src['boxes'], src['masks'],
                       kp_b25=src.get('kp_b25'), cond=cond)
    scores = predict_scores(c, model, cond)
    ev = sum((decode(conf, hsel, c['ids'], c['fps'], pp, LIMBS[li]) for li, (conf, hsel) in enumerate(scores)), [])
    return dict(events=ev, scores=scores, c=c, pp=pp, cond=cond)


def to_json(src, res, model_path, info):
    """기준선 hold_usage_prediction.json 과 같은 구조. frames 는 영상의 모든 프레임 (자세를 처리하지 않은 프레임은 보간값으로 판정)"""
    n, fps, ids = src['n_frames'], src['fps'], src['ids']
    state = {k: np.full(n, -1, int) for k in LIMBS}; events = []
    for limb, hid, a, b, sc in res['events']:
        state[limb][a:b + 1] = ids.index(hid)
        events.append(dict(limb=OUT_LIMB[limb], contact_type='hold', hold_id=hid, start_frame=int(a), end_frame=int(b),
                           sample_count=int(b - a + 1), duration_sec=round((b - a + 1) / fps, 4), mean_score=round(sc, 4)))
    events.sort(key=lambda e: (e['start_frame'], e['limb']))
    conf = {LIMBS[li]: res['scores'][li][0] for li in range(4)}
    frames = []
    for t in range(n):
        fr = dict(frame_index=t, timestamp_s=round(t / fps, 4))
        for k in LIMBS:
            hi = state[k][t]
            fr[OUT_LIMB[k]] = dict(contact=bool(hi >= 0), hold_id=ids[hi] if hi >= 0 else None, score=round(float(conf[k][t]), 4) if hi >= 0 else 0.0)
        frames.append(fr)
    pp = res['pp']
    return dict(dataset=None, video_name=src.get('name'), method='learned_gbdt', fps=fps, frame_stride=1, pose_frame_stride=src.get('pose_stride'),
                sample_fps=fps, sample_interval_sec=round(1 / fps, 6),
                parameters=dict(smooth_sec=pp['smooth'], on_threshold=pp['enter'], off_threshold=pp['exit'], max_gap_sec=pp['gap'], min_dwell_sec=pp['dwell'],
                                overlap='split_dwell'),
                model=dict(path=os.path.relpath(model_path, HERE) if os.path.isabs(model_path) else model_path, md5=info.get('md5'),
                           cond=res['cond'], note=info.get('note')),
                hold_count=len(ids), masked_hold_count=(res['c'] or {}).get('n_mask'), frame_count=n, event_count=len(events),
                events=events, frames=frames)


def write_output(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description='학습 기반 손발-홀드 접촉 판정 (gbdt + P2)')
    ap.add_argument('--input', required=True, help='output/<영상이름> (metadata.json, coordinates/, holdmap/)')
    ap.add_argument('--output', default=None, help='기본: <input>/hold_usage/hold_usage_prediction_learned.json')
    ap.add_argument('--model', default=DEFAULT_MODEL); ap.add_argument('--model-info', default=DEFAULT_INFO)
    ap.add_argument('--person', type=int, default=0, help='coordinates 의 person_index (기본 0 = SAM2 로 고른 클라이머)')
    a = ap.parse_args()
    model, info = load_model(a.model, a.model_info)
    src = load_system_output(a.input, a.person)
    print('입력: %s | 프레임 %d (자세 %d장, 간격 %s) | %.2f fps | 홀드 %d (마스크 %d)' % (
        src['name'], src['n_frames'], len(src['frame_index']), src['pose_stride'], src['fps'], len(src['ids']), sum(m is not None for m in src['masks'])))
    if src['pose_stride'] and src['pose_stride'] > 1:
        print('[주의] 자세 간격 %d 프레임. 이 모델은 매 프레임 자세로 학습·평가했다. 간격이 있을 때의 성능은 확인하지 않았다' % src['pose_stride'])
    res = predict(src, model, info)
    out = a.output or os.path.join(a.input, 'hold_usage', 'hold_usage_prediction_learned.json')
    write_output(out, to_json(src, res, a.model, info))
    for k in LIMBS:
        print('  %s 이벤트 %d' % (OUT_LIMB[k], sum(e[0] == k for e in res['events'])))
    print('저장:', out)


if __name__ == '__main__':
    main()
