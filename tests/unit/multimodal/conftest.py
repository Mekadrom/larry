from pathlib import Path

import pytest

from larry.multimodal.config.processor_configs import LarryProcessorConfig
from larry.multimodal.data.dataloading.dataloading import PretrainingMultimodalCollator
from larry.multimodal.processor.processor import LarryMultimodalPretrainProcessor
from tests.helpers.common import train_sentencepiece
from tests.helpers.multimodal_builders import pretraining_collator


@pytest.fixture(scope="module")
def collator(tmp_path_factory: pytest.TempPathFactory) -> PretrainingMultimodalCollator:
    root: Path = tmp_path_factory.mktemp("model")
    tokenizer = train_sentencepiece(root, ["hello there friend", "say this out loud", "a cat on a mat"], 24)
    config = LarryProcessorConfig(text_tokenizer_model_file_path=tokenizer)
    LarryMultimodalPretrainProcessor(config).save_pretrained(root / "processor")
    return pretraining_collator(str(root / "processor"))
