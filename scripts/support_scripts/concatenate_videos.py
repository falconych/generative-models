from moviepy.editor import VideoFileClip, concatenate_videoclips

video1 = VideoFileClip("video1.mp4")
video2 = VideoFileClip("video2.mp4")

final_clip = concatenate_videoclips([video1, video2], method="compose")
final_clip.write_videofile("merged_video.mp4")
