import cv2, numpy as np

def pixel_to_physical(u, v, H):
    """(пиксели) -> (x_мм, height_мм) через гомографию"""
    pt = np.array([[[float(u), float(v)]]], dtype=np.float32)
    result = cv2.perspectiveTransform(pt, H)
    return float(result[0,0,0]), float(result[0,0,1])

def get_characteristic_point(box, cls):
    x_mid = (box[0] + box[2]) / 2
    if cls == 1:
        y_meas = float(box[1])
    else:
        y_meas = ((box[1] + box[3]) / 2.0) - 5
    return x_mid, y_meas

def measure_height(box, cls, H, floor_y_mm):
    u, v = get_characteristic_point(box, cls)
    x_mm, y_mm = pixel_to_physical(u, v, H)
    return y_mm - floor_y_mm