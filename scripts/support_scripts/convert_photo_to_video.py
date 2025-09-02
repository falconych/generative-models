import cv2
import os

image_path = r"E:\SVD\generative-models\input_data\IMG_3854_v4.jpg"
output_dir = r"E:\SVD\generative-models\output_video\video_from_photo"

# Получаем имя файла без расширения
base_name = os.path.splitext(os.path.basename(image_path))[0]

# Формируем имя видеофайла
output_path = os.path.join(output_dir, f"{base_name}_video.mp4")

# Проверяем, что папка существует, если нет — создаем
os.makedirs(output_dir, exist_ok=True)

img = cv2.imread(image_path)
height, width, _ = img.shape

fps = 15
duration = 5
num_frames = fps * duration

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

for _ in range(num_frames):
    video_writer.write(img)

video_writer.release()
print(f"Video saved as {output_path}")
