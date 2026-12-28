import argparse
import logging

import gradio as gr
import numpy as np
import torch
from matplotlib.figure import Figure

from larry.common.utils import reexec_with_hash_seed, set_seed_everywhere
from larry.common.utils.init_helpers import import_submodules
from larry.voice.config.evaluation.recognizer_configs import LarrySpeechEncoderRecognizerConfig
from larry.voice.evaluation.gradio.audio import gradio_waveform
from larry.voice.evaluation.speech_recognition import LarrySpeechEncoderRecognizer
from larry.voice.training.voice_viz_callbacks import SpeechEncoderVizCallback
from larry.voice.utils import collapse_ctc_emissions

log = logging.getLogger(__name__)

class SpeechEncoderInterface:
    def __init__(self, model: LarrySpeechEncoderRecognizer, device: torch.device) -> None:
        self.recognizer = model
        self.device = device

    def waveform(self, audio: tuple[int, np.ndarray] | None) -> torch.Tensor:
        return gradio_waveform(audio, self.recognizer.config.sample_rate)

    @torch.inference_mode()
    def infer(self, audio: tuple[int, np.ndarray] | None) -> tuple[Figure, str]:
        waveform = self.waveform(audio)
        waveforms = waveform[None].to(self.device)
        lengths = torch.tensor([waveform.shape[-1]], device=self.device)

        output = self.recognizer.model(waveforms, lengths)
        blank = self.recognizer.model.config.vocab_size

        log_probs = output.logits[0, :int(output.ctc_lengths[0])].float().cpu()
        greedy = log_probs.argmax(-1)
        greedy_text = self.recognizer.tokenizer.decode(
            collapse_ctc_emissions(greedy, blank=blank)
        )

        figure = SpeechEncoderVizCallback.alignment_figure(
            self.recognizer.tokenizer,
            mels=output.mels[0, :, :int(output.mel_lengths[0])].float().cpu(),
            mel_seconds=self.recognizer.model.frontend.hop_length / self.recognizer.config.sample_rate,
            forced=None,
            frame_seconds=self.recognizer.model.encoder1.frame_seconds / self.recognizer.model.config.ctc_upsample,
            target_text="",
            greedy_text=greedy_text,
            blank=blank,
        )
        return figure, greedy_text

    def launch(self) -> None:
        gr.Interface(
            fn=self.infer,
            inputs=[gr.Audio(label="input")],
            outputs=[gr.Plot(label="greedy alignment"), gr.Textbox(label="greedy transcript")],
        ).launch()


def main() -> None:
    """Main entrypoint for the gradio interface for the larry-speech-encoder model."""
    argparser = argparse.ArgumentParser(
        prog="eval-speech-encoder",
        description="Entrypoint for the speech encoder gradio eval interface.",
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
        help="A local model directory or a huggingface model id to load the speech encoder from."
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
    recognizer = LarrySpeechEncoderRecognizer(LarrySpeechEncoderRecognizerConfig(model_path=args.model), device)
    SpeechEncoderInterface(recognizer, device).launch()


if __name__ == "__main__":
    main()
