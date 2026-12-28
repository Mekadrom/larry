import gradio as gr
import numpy as np
import torch
import torchaudio.functional as AF

PCM_SCALES = {np.dtype(np.int16): 32768.0, np.dtype(np.int32): 2147483648.0}


def gradio_waveform(audio: tuple[int, np.ndarray] | None, sample_rate: int, label: str = "audio") -> torch.Tensor:
    if audio is None:
        raise gr.Error(f"record or upload the {label} first")

    source_rate, samples = audio
    waveform = torch.from_numpy(samples.astype(np.float32) / PCM_SCALES.get(samples.dtype, 1.0))
    if waveform.dim() == 2:
        waveform = waveform.mean(dim=1)

    if source_rate != sample_rate:
        waveform = AF.resample(waveform, source_rate, sample_rate)

    return waveform


def gradio_clip(waveform: torch.Tensor, sample_rate: int) -> tuple[int, np.ndarray]:
    return sample_rate, waveform.clamp(-1.0, 1.0).float().cpu().numpy()
