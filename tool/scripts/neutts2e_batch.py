"""Hàm batch inference tối ưu cho NeuTTS-2E (bucket theo độ dài câu + giới hạn max_new_tokens).

Hỗ trợ cả giọng preset ('emily', 'sophie', 'paul', 'steven') lẫn giọng clone qua ref_codes/ref_text,
cho phép truyền emotion đồng nhất hoặc theo từng câu, tự sắp xếp lại đúng thứ tự đầu vào và fallback an toàn.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _resolve_pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def _decode_row(tts, gen_ids: list[int], speech_end_id: int, apply_watermark: bool) -> np.ndarray:
    if speech_end_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(speech_end_id)]
    out_str = tts.tokenizer.decode(gen_ids, skip_special_tokens=False)
    wav = tts._decode(out_str)
    if apply_watermark and getattr(tts, "watermarker", None) is not None:
        wav = tts.watermarker.apply_watermark(wav, sample_rate=24_000)
    return np.asarray(wav, dtype=np.float32)


def infer_neutts2e_batch(
    tts,
    texts: Sequence[str],
    speaker: str = "emily",
    emotions: str | Sequence[str | None] | None = None,
    batch_size: int = 48,
    ref_codes=None,
    ref_text: str | None = None,
    temperature: float = 1.0,
    top_k: int = 50,
    apply_watermark: bool = False,
    sort_by_length: bool = True,
) -> list[np.ndarray]:
    """Tổng hợp hàng loạt câu thoại tiếng Anh bằng NeuTTS-2E trên CUDA theo batch tối ưu tốc độ."""
    texts_list = list(texts)
    n_total = len(texts_list)
    if n_total == 0:
        return []

    if isinstance(emotions, (list, tuple)):
        if len(emotions) != n_total:
            raise ValueError(f"emotions length ({len(emotions)}) != texts length ({n_total})")
        emo_list = list(emotions)
    else:
        emo_list = [emotions] * n_total

    if ref_codes is None or ref_text is None:
        ref_codes, ref_text = tts._speaker(speaker)

    if getattr(tts, "_is_quantized_model", False):
        return [
            np.asarray(
                tts.infer(txt, speaker=speaker, emotion=emo or "neutral", temperature=temperature, top_k=top_k),
                dtype=np.float32,
            )
            for txt, emo in zip(texts_list, emo_list)
        ]

    pad_id = _resolve_pad_id(tts.tokenizer)
    speech_end_id = tts.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
    device = tts.backbone.device

    # Bucket sort theo độ dài text để tránh câu ngắn chờ câu dài trong cùng batch
    order = list(range(n_total))
    if sort_by_length:
        order.sort(key=lambda idx: len(texts_list[idx]))

    out_ordered: list[np.ndarray | None] = [None] * n_total
    bs = max(1, int(batch_size))

    for start in range(0, n_total, bs):
        batch_indices = order[start : start + bs]
        prompts: list[list[int]] = []
        max_words = 1
        for orig_idx in batch_indices:
            txt = texts_list[orig_idx]
            max_words = max(max_words, len(txt.split()))
            checked = tts._check_emotion(emo_list[orig_idx])
            prompts.append(tts._apply_chat_template(ref_codes, ref_text, txt, checked))

        max_len = max(len(p) for p in prompts)
        # 50 speech tokens/sec; mỗi từ tiếng Anh ~0.35s (~18 tokens), dư 36 tokens/từ + 90 margin
        allowed_ctx = max(120, int(tts.max_context) - max_len)
        max_new = min(allowed_ctx, max(140, max_words * 36 + 90))

        input_ids = torch.full((len(prompts), max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(prompts), max_len), dtype=torch.long, device=device)
        for row_idx, ids in enumerate(prompts):
            n = len(ids)
            input_ids[row_idx, max_len - n :] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[row_idx, max_len - n :] = 1

        torch.manual_seed(tts._call_seed())
        with torch.no_grad():
            outputs = tts.backbone.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                eos_token_id=speech_end_id,
                pad_token_id=pad_id,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                use_cache=True,
                min_new_tokens=20,
            )

        for row_idx, orig_idx in enumerate(batch_indices):
            gen_ids = outputs[row_idx, max_len:].detach().cpu().numpy().tolist()
            try:
                wav = _decode_row(tts, gen_ids, speech_end_id, apply_watermark)
            except ValueError:
                logger.warning("Batch decode missed speech tokens at index %d; fallback single infer", orig_idx)
                out_str = tts._infer_torch(prompts[row_idx], temperature=temperature, top_k=top_k)
                wav = np.asarray(tts._decode(out_str), dtype=np.float32)
            out_ordered[orig_idx] = wav

    return [w for w in out_ordered if w is not None]
