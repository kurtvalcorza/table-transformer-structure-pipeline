"""transformers 5.x compatibility: the PIL image processor, the null `dilation` and the removed load keyword.

No network and no weights: the snapshot is the repository's committed config.json and
preprocessor_config.json, and the model load builds the architecture from the config the loader passes instead
of reading model.safetensors. The workshop's stage file has its own loader and is held to the same contract.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from table_intelligence_workshop_support import STAGE_FILE
from table_transformer_structure_pipeline.pipeline import (
    DEFAULT_WEIGHTS_DIR,
    MANIFEST_NAME,
    MODEL_ID,
    MODEL_REVISION,
    TableTransformerStructurePipeline,
    load_image_processor,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5
needs_5 = pytest.mark.skipif(not TRANSFORMERS_5, reason="4.x has one backend and accepts a null dilation")


@pytest.fixture
def config_snapshot(tmp_path):
    files = []
    for name in ("config.json", "preprocessor_config.json"):
        shutil.copyfile(DEFAULT_WEIGHTS_DIR / name, tmp_path / name)
        data = (tmp_path / name).read_bytes()
        files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"modelId": MODEL_ID, "revision": MODEL_REVISION, "files": files}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.fixture
def model_from_config(monkeypatch):
    """Build from config instead of reading the checkpoint; 5.x's rejection of the old keyword is kept."""
    from transformers import TableTransformerConfig, TableTransformerForObjectDetection

    seen = []

    def from_pretrained(cls, location, config=None, **kwargs):
        seen.append({**kwargs, "config": config})
        if TRANSFORMERS_5 and "use_pretrained_backbone" in kwargs:
            raise TypeError("unexpected keyword argument 'use_pretrained_backbone'")
        return cls(config or TableTransformerConfig.from_pretrained(location))

    monkeypatch.setattr(TableTransformerForObjectDetection, "from_pretrained", classmethod(from_pretrained))
    return seen


def test_the_pinned_config_still_has_the_null_dilation():
    config = json.loads((DEFAULT_WEIGHTS_DIR / "config.json").read_text(encoding="utf-8"))
    assert config["dilation"] is None and config["use_timm_backbone"] is False


def test_the_load_builds_the_pinned_architecture_on_eager_attention(config_snapshot, model_from_config):
    pipe = TableTransformerStructurePipeline.from_pretrained(device="cpu", weights_dir=config_snapshot)
    model, processor = pipe._require_model()
    assert model.config._attn_implementation == "eager"
    assert type(processor).__name__ == "DetrImageProcessor" + ("Pil" if TRANSFORMERS_5 else "")
    (kwargs,) = model_from_config
    if TRANSFORMERS_5:
        assert "use_pretrained_backbone" not in kwargs and kwargs["config"].dilation is False
    else:
        assert kwargs["use_pretrained_backbone"] is False


@needs_5
def test_load_image_processor_refuses_a_non_pil_backend(monkeypatch):
    from transformers import AutoImageProcessor

    monkeypatch.setattr(
        AutoImageProcessor, "from_pretrained", classmethod(lambda cls, location, **kwargs: object())
    )
    with pytest.raises(RuntimeError, match="DetrImageProcessorPil"):
        load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)


def test_a_mixed_size_batch_masks_the_padding(config_snapshot, model_from_config):
    # Two images of different sizes share one padded batch; no encoder query may attend to a padded key.
    pipe = TableTransformerStructurePipeline.from_pretrained(device="cpu", weights_dir=config_snapshot)
    model, _ = pipe._require_model()
    gen = torch.Generator().manual_seed(0)
    pixel_values = torch.randn(2, 3, 128, 192, generator=gen)
    pixel_mask = torch.ones(2, 128, 192, dtype=torch.long)
    pixel_mask[1, :, 96:] = 0
    pixel_values[1, :, :, 96:] = 0
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, output_attentions=True)
    # The stride-32 feature map is 4 x 6; columns 3..5 of the second image are padding.
    for layer in outputs.encoder_attentions:
        attention = layer.reshape(2, -1, 24, 4, 6)
        assert bool((attention[1, ..., 3:] == 0).all())
        assert bool((attention[0] > 0).all())


@needs_5
def test_the_workshop_loader_follows_the_same_contract(config_snapshot, model_from_config):
    namespace = {"__name__": "workshop_under_test", "__file__": str(STAGE_FILE)}
    exec(compile(Path(STAGE_FILE).read_text(encoding="utf-8"), str(STAGE_FILE), "exec"), namespace)
    namespace["load_transformers"]()
    namespace["DEVICE"] = "cpu"
    namespace["STRUCTURE_DIR"] = config_snapshot
    processor, model = namespace["load_structure_model"]()
    assert type(processor).__name__ == "DetrImageProcessorPil"
    assert model.config._attn_implementation == "eager"
    assert not any(p.requires_grad for p in model.parameters())
    (kwargs,) = model_from_config
    assert "use_pretrained_backbone" not in kwargs and kwargs["config"].dilation is False
