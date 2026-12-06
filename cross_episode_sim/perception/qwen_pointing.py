"""Fine-tuned Qwen3-VL-8B pointing (4-bit nf4 base + LoRA adapter), the default pointer for the vocabulary it was
trained and tested on: the four fixture handles (fridge, microwave, kitchen cabinet, drawer), the dining table, the
grocery baskets and the household objects (cup, mug, bowl, pot, food container, packaged drink, small box).
Offline on 4,412 call-start test frames from both onboard cameras it scored 95% first-point-on-target vs Molmo2's 77%
(handles 95% vs 26%; handles of doors/drawers 35-70% open 71% vs 29%; 600 real photos 86% vs 81%). Known weak spot:
the dining table from the wrist camera (77% vs 86%).

Weights: Hugging Face DEFAULT_ADAPTER at a pinned revision (scripts/setup_eval_env.sh downloads it; the service
loads it from the HF cache, also offline). Pipeline prompts are long Molmo2-style descriptions; `qwen_query` maps them
to the short names the adapter was trained on, or returns None for prompt types it was never tested on (stove
knobs/rows, buttons, room doors, interior empty spots, cookware on burners...), which stay with Molmo2.
POINTING_MODEL (molmo_pointing.MolmoPointer): qwen (default) | qwen_all | molmo. RGB-only proposals; points never
authorize robot motion."""
import re
import time

DEFAULT_ADAPTER = 'plnguyen2908/cross-episodic-sim-qwen3vl-pointer'
DEFAULT_ADAPTER_REVISION = 'b2d7f7c0ac1db3cd3bcf7403ed0aa64eda55d5da'
BASE_MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
PROMPT = ('Point to the {t}. Return only JSON: [{{"point_2d": [x, y], "label": "{t}"}}] with x, y in 0-1000 '
          'relative image coordinates. If it is not visible return [].')
OBJECTS = ('cup', 'mug', 'bowl', 'pot', 'food container', 'packaged drink', 'small box', 'packaged snack')
FIXTURES = (('microwave', 'microwave handle'), ('refrigerator', 'fridge handle'), ('fridge', 'fridge handle'),
            ('drawer', 'drawer handle'), ('cabinet', 'cabinet handle'))
COLOR = r'(?:(?:red|orange|yellow|green|blue|purple|pink|white|black|gray|grey|brown|light|dark|teal|cyan)\s+)?'


def qwen_query(text):
    """Short trained name (or a short referring phrase) for a pipeline pointing prompt, or None -> Molmo2."""
    t = ' '.join(str(text).lower().split())
    if any(w in t for w in ('room door', 'interior room', 'knob', 'button', 'burner', 'stove', 'keypad only')):
        return None
    if any(w in t for w in ('handle', 'door', 'edge of the')):
        for word, label in FIXTURES:
            if word in t:
                return label
        return None
    m = re.match(r'center of a visible empty, unobstructed spot on the horizontal support surface of the (.+?)[,.]', t)
    if m:
        r = m.group(1)
        if 'dining table' in r:
            return 'dining table'
        b = re.fullmatch(r'(orange|purple) baskets?', r)
        return f'{b.group(1)} basket' if b else None
    if re.fullmatch(r'(the )?dining tables?', t):
        return 'dining table'
    b = re.fullmatch(r'(the )?(orange|purple) baskets?', t)
    if b:
        return f'{b.group(2)} basket'
    if 'interior' in t or 'empty spot' in t or 'cookware' in t:
        return None
    if 'food container' in t or 'food storage box' in t:
        return 'food container'
    if 'packaged snack' in t or t.startswith('small portable rectangular blocks'):
        return 'small box'
    if 'packaged drink' in t or t.startswith('drink bottles'):
        return 'packaged drink'
    for o in OBJECTS:
        if re.fullmatch(rf'(the )?{COLOR}{o}(e?s)?', t):
            return t[4:] if t.startswith('the ') else t
    return None


def parse_points(text, width, height):
    pts = [(float(x) * width / 1000, float(y) * height / 1000)
           for x, y in re.findall(r'"point_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)', text)]
    return [(x, y) for x, y in pts if 0 <= x < width and 0 <= y < height]


def resolve_adapter(adapter=None):
    """A local adapter directory as given, else the pinned Hugging Face snapshot (from the HF cache when present)."""
    from pathlib import Path
    if adapter and Path(adapter).is_dir():
        return str(adapter)
    from huggingface_hub import snapshot_download
    repo = adapter or DEFAULT_ADAPTER
    return snapshot_download(repo, revision=DEFAULT_ADAPTER_REVISION if repo == DEFAULT_ADAPTER else None)


class QwenPointModel:
    """Loaded inside the qwen_point service (scripts/serve_sensor_model.py --kind qwen_point [--adapter DIR|REPO])."""

    def __init__(self, adapter=None, device='cuda:0', model=BASE_MODEL):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        from peft import PeftModel
        self.torch = torch
        self.adapter = resolve_adapter(adapter)
        self.processor = AutoProcessor.from_pretrained(model)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_use_double_quant=True)
        base = Qwen3VLForConditionalGeneration.from_pretrained(model, quantization_config=quant, dtype=torch.bfloat16,
                                                               device_map={'': device})
        self.model = PeftModel.from_pretrained(base, self.adapter).eval()

    def point(self, image, label):
        msg = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT.format(t=label)}]}]
        enc = self.processor.apply_chat_template(msg, tokenize=True, return_dict=True, return_tensors='pt',
                                                 add_generation_prompt=True).to(self.model.device)
        start = time.monotonic()
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=60, do_sample=False)
        raw = self.processor.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        return dict(raw=raw, points=parse_points(raw, *image.size), wall_seconds=time.monotonic() - start,
                    backend='qwen_point', label=label, adapter=self.adapter)
