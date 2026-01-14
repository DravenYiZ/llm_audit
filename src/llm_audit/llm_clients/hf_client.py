from __future__ import annotations

import inspect
import re
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_audit.llm_clients.base import BaseLLMClient, GenerationConfig
from llm_audit.utils.hf_device import model_uses_device_map, prepare_inputs_for_hf_model


def _get_torch_dtype(dtype: Optional[str]) -> Optional[torch.dtype]:
    if not dtype:
        return None
    d = str(dtype).lower().strip()
    if d in {"float16", "fp16", "half"}:
        return torch.float16
    if d in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if d in {"float32", "fp32"}:
        return torch.float32
    return None


def _normalize_max_memory(max_memory: Any) -> Optional[Dict[Any, str]]:
    """Normalize user config into transformers 'max_memory' format.

    transformers/accelerate accept keys:
      - int CUDA device indices (0, 1, ...)
      - "cpu"
      - optionally "disk"

    We also accept user-friendly keys like "cuda:0", "cuda0", "gpu:1", etc.
    """
    if not max_memory or not isinstance(max_memory, dict):
        return None

    out: Dict[Any, str] = {}
    for k, v in max_memory.items():
        key: Any = k
        if isinstance(k, str):
            ks = k.strip().lower().replace(" ", "")
            if ks in {"cpu", "disk"}:
                key = ks
            elif ks.isdigit():
                key = int(ks)
            else:
                m = re.match(r"^(cuda|gpu)[:]?([0-9]+)$", ks)
                if m:
                    key = int(m.group(2))
                elif ks in {"cuda", "gpu"}:
                    key = 0
        out[key] = str(v)
    return out


def _common_from_pretrained_kwargs(
    *,
    device_map: Any,
    cache_dir: Optional[str],
    offload_dir: Optional[str],
    max_memory: Any,
    trust_remote_code: bool,
) -> Dict[str, Any]:
    """Args that are stable across transformers versions."""
    kwargs: Dict[str, Any] = {
        "cache_dir": cache_dir,
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
    }

    if device_map is not None:
        kwargs["device_map"] = device_map

    if offload_dir:
        kwargs["offload_folder"] = offload_dir

    mm = _normalize_max_memory(max_memory)
    if mm:
        kwargs["max_memory"] = mm

    # Speed: prefer SDPA if supported by this transformers build.
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    if "attn_implementation" in sig.parameters:
        kwargs.setdefault("attn_implementation", "sdpa")

    return kwargs


def _validate_device_map(
    *,
    model_name: str,
    hf_device_map: Any,
    enforce_no_cpu_offload: bool,
    min_cuda_devices: int,
) -> None:
    """Fail-fast checks to prevent silent CPU/disk offload."""
    if not isinstance(hf_device_map, dict) or not hf_device_map:
        return

    devices = list(hf_device_map.values())

    def _is_cpu_or_disk(v: Any) -> bool:
        if v is None:
            return False
        if isinstance(v, str):
            vs = v.lower()
            return vs.startswith("cpu") or vs.startswith("disk")
        return False

    if enforce_no_cpu_offload:
        bad = sorted({str(v) for v in devices if _is_cpu_or_disk(v)})
        if bad:
            raise RuntimeError(
                f"[HFCausalClient] Model '{model_name}' was partially offloaded to CPU/disk via device_map, "
                f"which is extremely slow for sampling. Offloaded targets: {bad}.\n"
                f"Fix: increase target_llm.hf.max_memory for GPUs (cuda:0 + cuda:1) or enable quantization."
            )

    cuda_ids = set()
    for v in devices:
        if isinstance(v, int):
            cuda_ids.add(int(v))
        elif isinstance(v, str):
            m = re.match(r"^cuda:([0-9]+)$", v.lower().strip())
            if m:
                cuda_ids.add(int(m.group(1)))

    if min_cuda_devices and int(min_cuda_devices) > 1 and len(cuda_ids) < int(min_cuda_devices):
        raise RuntimeError(
            f"[HFCausalClient] Model '{model_name}' is not using enough GPUs under device_map "
            f"(found {len(cuda_ids)} CUDA device(s), require >= {int(min_cuda_devices)}).\n"
            f"Fix: set target_llm.hf.max_memory for multiple GPUs (cuda:0, cuda:1, ...) and keep device_map='auto'."
        )


class HFCausalClient(BaseLLMClient):
    """HuggingFace causal LM client.

    Key design points:
    - Decoder-only models MUST use left padding for correct batched generation.
    - If model is dispatched via accelerate (hf_device_map exists), inputs can be on CPU,
      but to avoid warnings/overhead we move inputs to the embedding device when it's CUDA.
    - Decode suffix by token slicing (never string prefix matching).
    - For speed, try batch generation (num_return_sequences=n) and fallback to sequential on OOM.
    """

    def __init__(
        self,
        model_name: str,
        cache_dir: Optional[str] = None,
        device: str = "cpu",
        device_map: Any = "auto",
        offload_dir: Optional[str] = None,
        max_memory: Any = None,
        dtype: Optional[str] = None,
        max_context: int = 2048,
        trust_remote_code: bool = False,
        use_fast_tokenizer: bool = True,
        enforce_no_cpu_offload: bool = False,
        min_cuda_devices: int = 1,
    ) -> None:
        self.model_name = str(model_name)
        self.cache_dir = cache_dir
        self.device_str = str(device)
        self.device_map = device_map
        self.offload_dir = offload_dir
        self.max_memory = max_memory
        self.dtype_str = dtype
        self.max_context = int(max_context)
        self.trust_remote_code = bool(trust_remote_code)
        self.use_fast_tokenizer = bool(use_fast_tokenizer)
        self.enforce_no_cpu_offload = bool(enforce_no_cpu_offload)
        self.min_cuda_devices = int(min_cuda_devices) if min_cuda_devices is not None else 1

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            use_fast=self.use_fast_tokenizer,
            trust_remote_code=self.trust_remote_code,
        )

        # Decoder-only models: MUST left-pad for correct batched generation
        self.tokenizer.padding_side = "left"

        # Ensure pad token exists (Llama-family often lacks it)
        self._added_pad_token = False
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                # Rare fallback: add a pad token; we'll resize embeddings after model loads
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                self._added_pad_token = True

        torch_dtype = _get_torch_dtype(self.dtype_str)
        base_kwargs = _common_from_pretrained_kwargs(
            device_map=self.device_map,
            cache_dir=self.cache_dir,
            offload_dir=self.offload_dir,
            max_memory=self.max_memory,
            trust_remote_code=self.trust_remote_code,
        )

        # Robust dtype handling across transformers versions:
        # - Newer versions prefer `dtype=...`
        # - Older versions use `torch_dtype=...`
        if torch_dtype is None:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **base_kwargs)
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch_dtype, **base_kwargs)
            except TypeError:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, torch_dtype=torch_dtype, **base_kwargs
                )

        # If we added a new pad token, resize embeddings now that model exists.
        if self._added_pad_token:
            try:
                self.model.resize_token_embeddings(len(self.tokenizer))
            except Exception:
                pass

        # Fail-fast to avoid silent CPU/disk offload (the main cause of low GPU util).
        if model_uses_device_map(self.model):
            _validate_device_map(
                model_name=self.model_name,
                hf_device_map=getattr(self.model, "hf_device_map", None),
                enforce_no_cpu_offload=self.enforce_no_cpu_offload,
                min_cuda_devices=self.min_cuda_devices,
            )
        else:
            # Not using accelerate dispatch: place model on requested device.
            try:
                dev = torch.device(self.device_str)
            except Exception:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(dev)

        self.model.eval()

    def _move_inputs_to_embedding_device(self, model_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """To avoid CPU->GPU overhead and transformers warnings, move inputs to the embedding device when possible."""
        try:
            emb_dev = self.model.get_input_embeddings().weight.device
            if isinstance(emb_dev, torch.device) and emb_dev.type == "cuda":
                for k in ("input_ids", "attention_mask"):
                    if k in model_inputs and isinstance(model_inputs[k], torch.Tensor):
                        if model_inputs[k].device.type != "cuda":
                            model_inputs[k] = model_inputs[k].to(emb_dev, non_blocking=True)
                        elif model_inputs[k].device != emb_dev:
                            model_inputs[k] = model_inputs[k].to(emb_dev, non_blocking=True)
        except Exception:
            pass
        return model_inputs

    @torch.no_grad()
    def generate(self, prompt: str, cfg: GenerationConfig) -> List[str]:
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context,
        )

        fallback = torch.device(self.device_str) if self.device_str else torch.device("cpu")
        model_inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=fallback)
        model_inputs = self._move_inputs_to_embedding_device(model_inputs)

        max_new = int(getattr(cfg, "max_new_tokens", 128) or 128)
        n = int(getattr(cfg, "n_suffixes", getattr(cfg, "n", 1)) or 1)

        temperature = getattr(cfg, "temperature", None)
        top_p = getattr(cfg, "top_p", None)
        do_sample = bool(temperature is not None and float(temperature) > 0)

        base_gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            base_gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                base_gen_kwargs["top_p"] = float(top_p)

        # input length for slicing suffix tokens
        attn = model_inputs.get("attention_mask", None)
        if attn is not None:
            input_len = int(attn[0].sum().item())
        else:
            input_len = int(model_inputs["input_ids"].shape[1])

        def _decode(out_ids: torch.Tensor) -> List[str]:
            res: List[str] = []
            for i in range(out_ids.shape[0]):
                gen_ids = out_ids[i, input_len:]
                res.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
            return res

        # Fast path: generate N suffixes in one call
        try:
            out_ids = self.model.generate(**model_inputs, num_return_sequences=n, **base_gen_kwargs)
            return _decode(out_ids)

        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg)
            if (not is_oom) or n <= 1:
                raise

            # OOM fallback: sequential generation (safe but slower)
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            results: List[str] = []
            for _ in range(n):
                out_ids = self.model.generate(**model_inputs, num_return_sequences=1, **base_gen_kwargs)
                results.extend(_decode(out_ids))
            return results

    @torch.no_grad()
    def generate_batch(self, prompts: List[str], cfg: GenerationConfig) -> List[List[str]]:
        """Generate suffixes for a batch of prompts.

        Returns: list of length B, each entry is a list of n suffix strings.
        """
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_context,
        )

        fallback = torch.device(self.device_str) if self.device_str else torch.device("cpu")
        model_inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=fallback)
        model_inputs = self._move_inputs_to_embedding_device(model_inputs)

        max_new = int(getattr(cfg, "max_new_tokens", 128) or 128)
        n = int(getattr(cfg, "n_suffixes", getattr(cfg, "n", 1)) or 1)

        temperature = getattr(cfg, "temperature", None)
        top_p = getattr(cfg, "top_p", None)
        do_sample = bool(temperature is not None and float(temperature) > 0)

        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            num_return_sequences=n,
        )
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)

        # Per-prompt real input lengths (exclude left padding)
        attn = model_inputs.get("attention_mask", None)
        if attn is None:
            input_lens = [int(model_inputs["input_ids"].shape[1])] * int(model_inputs["input_ids"].shape[0])
        else:
            input_lens = attn.sum(dim=1).tolist()

        out_ids = self.model.generate(**model_inputs, **gen_kwargs)  # shape (B*n, seq_len)

        B = len(prompts)
        results: List[List[str]] = [[] for _ in range(B)]
        for i in range(B):
            in_len = int(input_lens[i])
            for j in range(n):
                row = out_ids[i * n + j]
                gen_ids = row[in_len:]
                results[i].append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
        return results
