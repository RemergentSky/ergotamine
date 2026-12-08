import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load_export_script():
    spec = importlib.util.spec_from_file_location(
        "export_splash", ROOT / "scripts" / "export_splash.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_strip_unsloth_generation_prompt_preserves_official_template():
    mod = _load_export_script()
    official = (
        "{%- if not state.effort_emitted -%}\n"
        "    {{- emit_thinking_effort() -}}\n"
        "{%- endif -%}\n"
    )
    unsloth = (
        official
        + "{%- if add_generation_prompt -%}\n"
        + '    {{- "<|message_model|>" -}}\n'
        + "{%- endif -%}\n"
    )
    assert mod.strip_unsloth_generation_prompt(unsloth) == official
    assert mod.strip_unsloth_generation_prompt(official) == official


def test_fix_tokenizer_chat_template_updates_processor_and_inner_tokenizer():
    mod = _load_export_script()
    official = "{%- if not state.effort_emitted -%}\n    {{- emit_thinking_effort() -}}\n{%- endif -%}\n"
    unsloth = official + '{%- if add_generation_prompt -%}\n    {{- "<|message_model|>" -}}\n{%- endif -%}\n'
    inner = SimpleNamespace(chat_template=unsloth)
    proc = SimpleNamespace(chat_template=unsloth, tokenizer=inner)

    assert mod.fix_tokenizer_chat_template(proc) is True
    assert proc.chat_template == official
    assert inner.chat_template == official
    assert mod.fix_tokenizer_chat_template(proc) is False


def test_zone_scales_parsing_and_lora_b_scaling():
    mod = _load_export_script()
    scales = mod.parse_zone_scales("prelude=0.8,core=0.35,coda=1.25")
    assert scales == {"prelude": 0.8, "core": 0.35, "coda": 1.25}

    class FakeTensor:
        def __init__(self, v):
            self.v = v

        def mul_(self, s):
            self.v *= s

    class FakeParam:
        def __init__(self, v):
            self.data = FakeTensor(v)

    params = {
        "base.model.layers.2.self_attn.wq_du.lora_B.default.weight": FakeParam(1.0),
        "base.model.layers.10.self_attn.wq_du.lora_B.default.weight": FakeParam(2.0),
        "base.model.layers.20.self_attn.wq_du.lora_B.default.weight": FakeParam(4.0),
        "base.model.layers.10.self_attn.wq_du.lora_A.default.weight": FakeParam(9.0),
    }

    class FakeModel:
        def named_parameters(self):
            return params.items()

    counts = mod.apply_zone_scales_to_adapter(FakeModel(), scales)
    assert counts == {"prelude": 1, "core": 1, "coda": 1}
    assert params["base.model.layers.2.self_attn.wq_du.lora_B.default.weight"].data.v == 0.8
    assert params["base.model.layers.10.self_attn.wq_du.lora_B.default.weight"].data.v == 0.7
    assert params["base.model.layers.20.self_attn.wq_du.lora_B.default.weight"].data.v == 5.0
    assert params["base.model.layers.10.self_attn.wq_du.lora_A.default.weight"].data.v == 9.0

