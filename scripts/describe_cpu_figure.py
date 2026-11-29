"""Generate a VLM description for the extracted figure 4 of the article."""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from retrieval.chunker import read_chunks

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
DATA = Path("/app/data")


def main():
    chunk = next(
        chunk for chunk in read_chunks(DATA / "chunks.jsonl")
        if chunk.kind == "figure" and chunk.page == 19 and chunk.section.startswith("Fig. 4 ")
    )
    source = DATA / "figures" / f"{chunk.id}.png"
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    image.thumbnail((768, 768))
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForVision2Seq.from_pretrained(MODEL_ID, use_safetensors=True).eval()
    instruction = (
        "The header is LOMAR. Its five branches are labeled LLM, Objective, Memory, "
        "Action, and Rethink. Describe the branching layout and name those five labels."
    )
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": instruction},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt")
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    text = processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    if not text:
        raise RuntimeError("The VLM returned an empty description")
    evidence = {
        "kind": chunk.kind, "page": chunk.page, "section": chunk.section,
        "model": MODEL_ID, "prompt": instruction, "text": text,
    }
    (DATA / "figure4_cpu.png").write_bytes(source.read_bytes())
    (DATA / "figure4_cpu.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
