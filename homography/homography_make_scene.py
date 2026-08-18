import cv2
import numpy as np

# Передать изображение
img = cv2.imread('test.jpg')

# Углы опорного прямоугольника на исходном фото
src_rect_1 = np.float32([[1296, 434], [1783, 423], [1765, 905], [1295, 932]])

# Реальные размеры прямоугольника и желаемый масштаб
real_w_mm = 3000
real_h_mm = 3000
scale = 0.5  # пикселей на мм
w = int(real_w_mm * scale)
h = int(real_h_mm * scale)

# Поля вокруг прямоугольника (можно подобрать под свою сцену)
border = 500
out_w = w + 2 * border
out_h = h + 2 * border

# Прямоугольник в центре выходного изображения
dst_rect_center = np.float32([
    [border, border],
    [border + w - 1, border],
    [border + w - 1, border + h - 1],
    [border, border + h - 1]
])

H = cv2.getPerspectiveTransform(src_rect_1, dst_rect_center)
result = cv2.warpPerspective(img, H, (out_w, out_h))

print(H)

cv2.imwrite('rectified_scene_1.jpg', result)



#src_rect = np.float32([[1380, 269], [1556, 265], [1555, 363], [1382, 368]])