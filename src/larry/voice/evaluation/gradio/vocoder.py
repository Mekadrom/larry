import argparse
import logging

import gradio as gr
import numpy as np
import torch
import torchaudio.functional as AF
from matplotlib.figure import Figure

from larry.common.utils import reexec_with_hash_seed, set_seed_everywhere
from larry.common.utils.init_helpers import import_submodules
from larry.voice.config.evaluation.evaluation_configs import PretrainedVocoderConfig
from larry.voice.evaluation.vocoding import MelVocoder
from larry.voice.training.voice_viz_callbacks import VoiceVizCallback

log = logging.getLogger(__name__)

PCM_SCALES = {np.dtype(np.int16): 32768.0, np.dtype(np.int32): 2147483648.0}


class VocoderInterface:
    def __init__(self, vocoder: MelVocoder, device: torch.device) -> None:
        self.vocoder = vocoder
        self.device = device

    def waveform(self, audio: tuple[int, np.ndarray] | None) -> torch.Tensor:
        if audio is None:
            raise gr.Error("record or upload some audio first")

        sample_rate, samples = audio
        waveform = torch.from_numpy(samples.astype(np.float32) / PCM_SCALES.get(samples.dtype, 1.0))
        if waveform.dim() == 2:
            waveform = waveform.mean(dim=1)

        if sample_rate != self.vocoder.sample_rate:
            waveform = AF.resample(waveform, sample_rate, self.vocoder.sample_rate)

        return waveform

    @torch.inference_mode()
    def infer(self, audio: tuple[int, np.ndarray] | None) -> tuple[Figure, tuple[int, np.ndarray]]:
        waveform = self.waveform(audio)
        waveforms = waveform[None].to(self.device)
        lengths = torch.tensor([waveform.shape[-1]], device=self.device)

        mels, mel_lengths = self.vocoder.frontend(waveforms, lengths)
        generated = self.vocoder.generate(mels, mel_lengths)
        fake_mels, fake_lengths = self.vocoder.frontend(generated.waveforms, generated.waveform_lengths)

        frames = int(torch.minimum(mel_lengths[0], fake_lengths[0]))
        figure = VoiceVizCallback.comparison_figure(
            mels[0, :, :frames].float().cpu(), fake_mels[0, :, :frames].float().cpu(), self.vocoder.frame_seconds,
        )
        clip = generated.clips()[0].clamp(-1.0, 1.0).float().cpu().numpy()
        return figure, (self.vocoder.sample_rate, clip)

    def launch(self) -> None:
        gr.Interface(
            fn=self.infer,
            inputs=[gr.Audio(label="input")],
            outputs=[gr.Plot(label="mels: input, vocoded, difference"), gr.Audio(label="vocoded")],
        ).launch()


def main() -> None:
    """Main entrypoint for the gradio interface for the larry-vocoder model."""
    argparser = argparse.ArgumentParser(
        prog="eval-vocoder",
        description="Entrypoint for the vocoder gradio eval interface.",
    )

    argparser.add_argument(
        "--seed",
        type=int,
        required=False,
        default=42,
        help="Random seed for literally every operation I could find to set the seed for."
    )

    argparser.add_argument(
        "--model",
        type=str,
        required=True,
        help="A local model directory or a huggingface model id to load the vocoder from."
    )

    argparser.add_argument(
        "--device",
        type=str,
        required=False,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="What device to load the model to for inference."
    )

    args = argparser.parse_args()
    reexec_with_hash_seed(args.seed)

    import_submodules("larry")

    set_seed_everywhere(args.seed)

    device = torch.device(args.device)
    vocoder = MelVocoder.from_config(PretrainedVocoderConfig(model_path=args.model, seed=args.seed), device)
    VocoderInterface(vocoder, device).launch()


if __name__ == "__main__":
    main()
