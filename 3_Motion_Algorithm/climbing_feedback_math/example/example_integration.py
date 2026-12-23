"""Run without installing packages: python example_integration.py"""
from climbing_metrics import compute_frame, demo_points, MHR70

# In your teammate's code replace this synthetic array with real original-image XY.
model_xy = [None] * 70
for name,index in MHR70.items():
    model_xy[index] = demo_points()[name]

result = compute_frame(model_xy, layout='mhr70', coordinate_space='pixel')
print('SYNTHETIC TEST / 실제 등반 데이터 아님')
for key, metric in result['metrics'].items():
    value = metric['value']
    print(key, '판정 불가' if value is None else f"{value:.2f} {metric['unit']}")

# UI integration belongs to your teammate's code, e.g.:
# value = result['metrics']['left_elbow_deg']['value']
# ui.leftElbowValue.setText('—' if value is None else f'{value:.1f}°')
# This module has no PyQt, model or GPU dependency.
