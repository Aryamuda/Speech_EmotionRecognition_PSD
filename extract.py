import os
import torch
import soundfile as sf

model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', force_reload=False)
(get_speech_timestamps, _, _, _, _) = utils

audio, sr = sf.read('data/raw/Argument_Audio/full_scene.wav', dtype='float32')
assert sr == 16000, f"Expected 16000 Hz, got {sr}"

wav_tensor = torch.from_numpy(audio)
timestamps = get_speech_timestamps(
    wav_tensor, model, sampling_rate=16000,
    min_silence_duration_ms=300,
    min_speech_duration_ms=1000,
    max_speech_duration_s=5.0
)

os.makedirs("raw_clips", exist_ok=True)
for i, ts in enumerate(timestamps):
    clip = audio[ts['start']:ts['end']]
    sf.write(f"raw_clips/clip_{i:04d}.wav", clip, 16000)
