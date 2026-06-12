"""
야간 영상에서의 빛 번짐 현상을 이용한 교통신호등 인식
논문: "야간 영상에서의 빛 번짐 현상을 이용한 교통신호등 인식" (김민기, 2017)

파이프라인:
  1. HSV 변환 → V채널 전역 이진화 → 열림 연산 (점등 후보영역 추출)
  2. 크기 필터 → 원형도/종횡비 검사 (기하 FP 제거)
  3. 링(Ring) 탐색 → 채도 최대 링 선택 (빛 번짐 색상 추출)
  4. HSV 조건표 + RGB 보정표 → 신호등 색상 판별
  5. 결과 시각화
"""

import cv2
import numpy as np
import sys
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ──────────────────────────────────────────────
# 1. 전역 파라미터 (논문 설정값 기준)
# ──────────────────────────────────────────────
V_THRESH       = 200      # V채널 이진화 임계값 (밝기)
MIN_AREA       = 30       # 후보 최소 면적(px²)
MAX_AREA       = 15000    # 후보 최대 면적(px²)
CIRCULARITY_TH = 0.4      # 원형도 임계값
ASPECT_RATIO_TH = 2.0    # 종횡비 임계값 (1:2 초과 제거)
S_MIN_TH       = 40       # 신호등 판정 최소 채도 (논문 Ts)
V_MIN_TH       = 40       # 신호등 판정 최소 명도 (논문 Tv)
SV_SUM_TH      = 180      # S+V 최소 합 (논문 Tsv)
RING_STEP      = 2        # 링 반경 증가 간격 (px)
RING_MIN_RATIO = 0.8      # 최소 링 반경 비율 (0.8 * r_min)
RING_MAX_SCALE = 1.8      # 최대 링 반경 배율 (glow 영역만 탐색)


# ──────────────────────────────────────────────
# 2. 색상 판별 함수 (Table 1 기준)
# ──────────────────────────────────────────────
def classify_color_hsv(H, S, V):
    """
    논문 Table 1 기반 HSV 색상 분류.
    OpenCV H 범위: 0~179 (논문 0~360의 절반)
      Red    : H < 10  또는 H > 160
      Yellow : H 15~35
      Green  : H 35~90
    경계에 걸리면 tuple 반환 (빈도 0.5씩 누적, 논문 방식)
    """
    if S < S_MIN_TH or V < V_MIN_TH or (S + V) < SV_SUM_TH:
        return 'other'

    # 경계 구간
    if 10 <= H <= 15:
        return ('red', 'yellow')
    if 33 <= H <= 37:
        return ('yellow', 'green')

    # 일반 구간
    if H < 10 or H > 160:
        return 'red'
    if 15 <= H <= 33:
        return 'yellow'
    if 37 <= H <= 90:
        return 'green'

    return 'other'


def correct_color_rgb(color, R, G, B):
    """
    논문 Table 2: RGB 조건으로 색상 보정
    """
    if color == 'red':
        if G > R:
            return 'green'
    elif color == 'green':
        if R > G:
            return 'red'
    elif color == 'yellow':
        if R < 100 and G < 100:
            return 'red'
    return color


# ──────────────────────────────────────────────
# 3. 링 탐색 및 색상 추출 (핵심 알고리즘)
# ──────────────────────────────────────────────
def extract_ring_color(hsv_img, cx, cy, r_min):
    """
    논문 알고리즘: 발광영역 주변에서 채도 최대 링 탐색
    cx, cy: 외접원 중심  /  r_min: 외접원 반지름
    반환: (H_mean, S_mean, V_mean, best_ring_radius) 또는 None
    """
    h, w = hsv_img.shape[:2]
    r_start = max(int(RING_MIN_RATIO * r_min), 2)
    r_end   = int(r_min * RING_MAX_SCALE)

    if r_start >= r_end:
        return None, None

    # 픽셀별 중심 거리를 한 번만 계산 — Python 루프 + cv2.circle 제거
    Y, X   = np.ogrid[:h, :w]
    dist   = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    roi_mask = (dist >= r_start) & (dist < r_end)
    if not np.any(roi_mask):
        return None, None

    # 거리 기반으로 각 픽셀을 링 인덱스에 할당
    ring_idx = ((dist[roi_mask] - r_start) / RING_STEP).astype(np.int32)
    n_rings  = max(int(ring_idx.max()) + 1, 1)

    # np.bincount로 링별 H/S/V 합산 — 전체 벡터 연산
    hsv_roi = hsv_img[roi_mask].astype(np.float64)
    counts  = np.bincount(ring_idx, minlength=n_rings)
    sum_H   = np.bincount(ring_idx, weights=hsv_roi[:, 0], minlength=n_rings)
    sum_S   = np.bincount(ring_idx, weights=hsv_roi[:, 1], minlength=n_rings)
    sum_V   = np.bincount(ring_idx, weights=hsv_roi[:, 2], minlength=n_rings)

    valid  = counts >= 5
    if not np.any(valid):
        return None, None

    mean_S = np.where(valid, sum_S / np.maximum(counts, 1), -1.0)
    best_i = int(np.argmax(mean_S))

    if not valid[best_i]:
        return None, None

    best_r = r_start + best_i * RING_STEP
    H_mean = float(sum_H[best_i] / counts[best_i])
    S_mean = float(sum_S[best_i] / counts[best_i])
    V_mean = float(sum_V[best_i] / counts[best_i])

    return (H_mean, S_mean, V_mean), best_r


# ──────────────────────────────────────────────
# 4. 단일 이미지 처리 메인 함수
# ──────────────────────────────────────────────
def process_image(img_bgr, debug=False):
    """
    논문 전체 파이프라인 실행.
    반환: (result_img, detections)
      detections = [{'bbox':(x,y,w,h), 'color':str, 'confidence':float}, ...]
    """
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    V = img_hsv[:, :, 2]

    # ── Step 1: V채널 전역 이진화 + 열림 연산 ──────────────────
    _, binary = cv2.threshold(V, V_THRESH, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # ── Step 2: 윤곽선 추출 + 크기 필터 ──────────────────────
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        # 원형도 검사
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < CIRCULARITY_TH:
            continue

        # 종횡비 검사
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / (min(w, h) + 1e-5)
        if aspect > ASPECT_RATIO_TH:
            continue

        candidates.append(cnt)

    # ── Step 3~4: 링 탐색 → 색상 판별 ───────────────────────
    detections = []
    result_img = img_bgr.copy()
    img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    for cnt in candidates:
        (cx_f, cy_f), radius = cv2.minEnclosingCircle(cnt)
        cx, cy = int(cx_f), int(cy_f)
        r_min  = max(int(radius), 3)

        # 링 색상 추출
        best_hsv, best_r = extract_ring_color(img_hsv, cx, cy, r_min)
        if best_hsv is None:
            continue

        H_m, S_m, V_m = best_hsv

        # HSV 색상 분류
        color_result = classify_color_hsv(H_m, S_m, V_m)
        if color_result == 'other':
            continue

        # 튜플(경계)이면 빈도 0.5씩
        if isinstance(color_result, tuple):
            color = color_result[0]   # 간단히 첫 번째 선택
        else:
            color = color_result

        # RGB 보정
        roi = img_rgb[max(0, cy-r_min):cy+r_min, max(0, cx-r_min):cx+r_min]
        if roi.size > 0:
            R_m = float(np.mean(roi[:, :, 0]))
            G_m = float(np.mean(roi[:, :, 1]))
            B_m = float(np.mean(roi[:, :, 2]))
            color = correct_color_rgb(color, R_m, G_m, B_m)

        # 신뢰도 = S+V 정규화 (0~1)
        confidence = min((S_m + V_m) / 510.0, 1.0)

        x, y_bbox, w, h = cv2.boundingRect(cnt)
        detections.append({
            'bbox':       (x, y_bbox, w, h),
            'center':     (cx, cy),
            'radius':     r_min,
            'best_ring':  best_r,
            'color':      color,
            'H': H_m, 'S': S_m, 'V': V_m,
            'confidence': confidence
        })

    # ── 결과 그리기 ───────────────────────────────────────────
    COLOR_MAP = {
        'red':    (0, 0, 255),
        'green':  (0, 255, 0),
        'yellow': (0, 255, 255),
    }
    for det in detections:
        cx, cy   = det['center']
        r        = det['radius']
        br       = det['best_ring']
        color_bgr = COLOR_MAP.get(det['color'], (255, 255, 255))

        # 채도 최대 링 (흰 원)
        cv2.circle(result_img, (cx, cy), br, (255, 255, 255), 1)
        # 신호등 원
        cv2.circle(result_img, (cx, cy), r,  color_bgr, 2)
        # 레이블
        label = f"{det['color']} {det['confidence']:.2f}"
        cv2.putText(result_img, label,
                    (cx - r, cy - r - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1, cv2.LINE_AA)

    if debug:
        return result_img, detections, binary
    return result_img, detections


# ──────────────────────────────────────────────
# 5. 샘플 야간 신호등 이미지 생성 (테스트용)
# ──────────────────────────────────────────────
def make_sample_night_image():
    """
    논문 Fig.1 스타일의 합성 야간 신호등 이미지 생성
    빛 번짐(glow) 효과 포함
    """
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    def draw_light_with_glow(img, cx, cy, color_bgr, radius=22):
        # GaussianBlur로 빛 번짐 시뮬레이션 — Python 루프 + cv2.circle 반복 제거
        glow  = np.zeros_like(img)
        cv2.circle(glow, (cx, cy), radius * 3, color_bgr, -1)
        ksize = (radius * 5) | 1          # 홀수 커널 보장
        cv2.GaussianBlur(glow, (ksize, ksize), radius * 1.5, dst=glow)
        cv2.add(img, glow, img)           # 포화 덧셈 (cv2.add = uint8 클리핑)
        cv2.circle(img, (cx, cy), radius,     (255, 255, 255), -1)
        cv2.circle(img, (cx, cy), radius - 3, color_bgr,       -1)

    # 신호등 함체 1: 적색 점등
    box1_x, box1_y = 180, 100
    cv2.rectangle(img, (box1_x, box1_y), (box1_x+50, box1_y+130), (40, 40, 40), -1)
    draw_light_with_glow(img, box1_x+25, box1_y+25, (0, 0, 200))    # red ON
    cv2.circle(img, (box1_x+25, box1_y+65), 14, (20, 20, 20), -1)   # yellow OFF
    cv2.circle(img, (box1_x+25, box1_y+105), 14, (20, 20, 20), -1)  # green OFF

    # 신호등 함체 2: 녹색 점등
    box2_x, box2_y = 400, 80
    cv2.rectangle(img, (box2_x, box2_y), (box2_x+50, box2_y+130), (40, 40, 40), -1)
    cv2.circle(img, (box2_x+25, box2_y+25), 14, (20, 20, 20), -1)   # red OFF
    cv2.circle(img, (box2_x+25, box2_y+65), 14, (20, 20, 20), -1)   # yellow OFF
    draw_light_with_glow(img, box2_x+25, box2_y+105, (0, 200, 0))   # green ON

    # 배경: 가로등, 건물 불빛 등 노이즈
    cv2.circle(img, (80, 60),  8, (180, 180, 100), -1)   # 가로등
    cv2.circle(img, (560, 50), 6, (160, 160, 80), -1)
    cv2.rectangle(img, (300, 350), (360, 430), (30, 30, 30), -1)  # 건물
    cv2.rectangle(img, (310, 360), (325, 375), (0, 80, 120), -1) # 창문

    # 노이즈 추가 (야간 느낌)
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    return img


# ──────────────────────────────────────────────
# 6. 시각화 저장 함수
# ──────────────────────────────────────────────
def save_visualization(orig, binary, result, detections, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#1a1a2e')

    titles = ['Original Night Image', 'V-channel Binary (Candidates)', 'Traffic Light Recognition']
    images = [
        cv2.cvtColor(orig, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
    ]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(title, color='white', fontsize=12, pad=8)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    # 범례
    legend_items = [
        mpatches.Patch(color='red',    label='Red signal'),
        mpatches.Patch(color='lime',   label='Green signal'),
        mpatches.Patch(color='yellow', label='Yellow signal'),
        mpatches.Patch(color='white',  label='Best saturation ring'),
    ]
    fig.legend(handles=legend_items, loc='lower center', ncol=4,
               facecolor='#1a1a2e', edgecolor='#555',
               labelcolor='white', fontsize=9, bbox_to_anchor=(0.5, 0.01))

    # 검출 요약
    summary = f"Detected: {len(detections)} light(s)  |  "
    for det in detections:
        summary += f"{det['color'].upper()} (conf={det['confidence']:.2f})  "
    fig.text(0.5, 0.95, summary, ha='center', color='white', fontsize=10)

    plt.tight_layout(rect=[0, 0.06, 1, 0.93])
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[저장] {save_path}")


# ──────────────────────────────────────────────
# 7. 메인
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='야간 신호등 인식 (논문 재현)')
    parser.add_argument('--input',  '-i', type=str, default='img/src.png',
                        help='입력 이미지 경로 (기본: img/src.png)')
    parser.add_argument('--output', '-o', type=str, default='output.png',
                        help='결과 저장 경로')
    parser.add_argument('--v-thresh', type=int, default=V_THRESH,
                        help=f'V채널 이진화 임계값 (기본: {V_THRESH})')
    args = parser.parse_args()

    # 입력 이미지
    if args.input and os.path.exists(args.input):
        img = cv2.imread(args.input)
        if img is None:
            print(f"[오류] 이미지를 읽을 수 없습니다: {args.input}")
            sys.exit(1)
        print(f"[입력] {args.input}  ({img.shape[1]}x{img.shape[0]})")
    else:
        print("[샘플] 합성 야간 신호등 이미지 생성 중...")
        img = make_sample_night_image()

    # 처리
    result_img, detections, binary = process_image(img, debug=True)

    # 결과 출력
    print(f"\n── 검출 결과 ({'검출 없음' if not detections else f'{len(detections)}개'}) ──")
    for i, det in enumerate(detections, 1):
        print(f"  [{i}] 색상={det['color']:6s}  "
              f"신뢰도={det['confidence']:.2f}  "
              f"H={det['H']:.1f} S={det['S']:.1f} V={det['V']:.1f}  "
              f"center={det['center']}  best_ring_r={det['best_ring']}")

    # 시각화 저장 (번호 자동 부여)
    base, ext = os.path.splitext(args.output)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    n = 1
    while os.path.exists(f"{base}_{n:03d}{ext}"):
        n += 1
    save_path = f"{base}_{n:03d}{ext}"
    save_visualization(img, binary, result_img, detections, save_path)
    print("\n완료!")


if __name__ == '__main__':
    main()
