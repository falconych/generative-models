import time
from tqdm import tqdm
import torch
from diffusers import HunyuanVideoPipeline
from diffusers.utils import export_to_video

print("Loading the model...")
start_load = time.time()
pipe = HunyuanVideoPipeline.from_pretrained(
    r"E:\SVD\generative-models\hunyuanvideo",
    local_files_only=True
)

# Включаем offload моделей на CPU
pipe.enable_model_cpu_offload()

pipe.to("cuda")

# Переводим части модели в bfloat16
pipe.unet = pipe.unet.to(dtype=torch.bfloat16)
pipe.text_encoder = pipe.text_encoder.to(dtype=torch.bfloat16)
pipe.vae = pipe.vae.to(dtype=torch.bfloat16)

end_load = time.time()
print(f"Model loaded in {end_load - start_load:.2f} seconds")

prompt = "A futuristic cityscape with a flying white Audi car at sunset, ultra realistic 4k video"
num_frames = 45  # около 3 секунд при 15 fps
num_inference_steps = 25

print("Starting video generation...")
start_gen = time.time()

frames = []
for i in tqdm(range(num_frames), desc="Generating frames"):
    result = pipe(prompt=prompt, num_frames=1, num_inference_steps=num_inference_steps)
    frames.append(result.frames[0])

end_gen = time.time()
elapsed = end_gen - start_gen
print(f"Video generation completed in {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")

export_to_video(frames, "output_video/output_video1.mp4", fps=15)
print("Video successfully generated and saved to output_video/output_video1.mp4")
