"""Qwen 3.5 model loading, prompt formatting, batched generation, and layer discovery."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from neuro_bash.config import ModelConfig

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(
    r"```(?:bash|sh|shell|zsh|console|text)?\s*\n?(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)

# Substrings identifying multimodal/vision/embedding/head modules that should NOT be mutated
EXCLUDED_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "vision",
    "visual",
    "merger",
    "mm_projector",
    "multi_modal",
    "embed",
    "lm_head",
)


@dataclass(frozen=True)
class GenerationOutput:
    """Raw model decode alongside the extracted single-line/multi-line Bash command."""

    raw_text: str
    command: str


def extract_bash_command(raw_text: str) -> str:
    """Clean model output into an executable Bash command string.

    Handles Qwen 3.5 `<think>...</think>` blocks, markdown code fences,
    shell prompts (`$ `, `# `), inline backticks, and trailing prose.
    """
    if not raw_text:
        return ""

    text = _THINK_BLOCK_RE.sub("", raw_text)
    text = _THINK_UNCLOSED_RE.sub("", text).strip()
    if not text:
        return ""

    fence_match = _FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    lines: list[str] = []
    collecting_continuation = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if lines and not collecting_continuation:
                break
            continue
        if line.startswith("#") and not line.startswith("#!"):
            if lines:
                break
            continue

        # Strip common shell prompt prefixes like "$ find ." or "> ls"
        line = re.sub(r"^(?:\$|#|>)\s+", "", line)
        # Strip inline single-line backticks if the whole line is wrapped
        if len(line) >= 2 and line.startswith("`") and line.endswith("`"):
            line = line[1:-1].strip()

        if not line:
            continue

        lines.append(line)
        if line.endswith("\\"):
            collecting_continuation = True
        else:
            collecting_continuation = False
            # Single-command output: stop before trailing explanatory prose
            break

    cmd = "\n".join(lines).strip()
    if len(cmd) >= 2 and cmd.startswith("`") and cmd.endswith("`"):
        cmd = cmd[1:-1].strip()
    return cmd


def _is_excluded_module_path(module_path: str) -> bool:
    lowered = module_path.lower()
    return any(tok in lowered for tok in EXCLUDED_MODULE_SUBSTRINGS)


def discover_text_linear_full_names(model: nn.Module) -> list[str]:
    """Return full dotted names of language-model nn.Linear layers (excluding vision & lm_head)."""
    names: list[str] = []
    for full_name, module in model.named_modules():
        if not full_name or not isinstance(module, nn.Linear):
            continue
        if _is_excluded_module_path(full_name):
            continue
        names.append(full_name)
    return names


def discover_text_linear_modules(model: nn.Module) -> list[str]:
    """Return sorted unique leaf module names of language-model nn.Linear layers."""
    leaf_names = {full_name.rsplit(".", 1)[-1] for full_name in discover_text_linear_full_names(model)}
    return sorted(leaf_names)


def discover_vision_exclude_regex(model: nn.Module) -> str | None:
    """Return a regex matching vision/multimodal linear module paths if present on the model."""
    excluded_prefixes: set[str] = set()
    for full_name, module in model.named_modules():
        if not full_name or not isinstance(module, nn.Linear):
            continue
        lowered = full_name.lower()
        for key in ("vision", "visual", "merger", "mm_projector", "multi_modal"):
            if key in lowered:
                top_part = full_name.split(".")[0]
                excluded_prefixes.add(re.escape(top_part))
    if not excluded_prefixes:
        return None
    joined = "|".join(sorted(excluded_prefixes))
    return rf"^({joined})(\.|$)"


def resolve_torch_dtype(dtype_str: str) -> torch.dtype:
    """Resolve user dtype preference into a concrete torch.dtype."""
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "float32":
        return torch.float32
    if torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


class QwenBashGenerator:
    """Batched deterministic generator wrapping Qwen 3.5 (or any causal LM) for Bash synthesis."""

    def __init__(
        self,
        config: ModelConfig,
        model: nn.Module | None = None,
        tokenizer: object | None = None,
    ) -> None:
        self.config = config
        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch_dtype = resolve_torch_dtype(config.dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_id,
                trust_remote_code=config.trust_remote_code,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_id,
                torch_dtype=torch_dtype,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=config.trust_remote_code,
            )

        self._configure_tokenizer()
        self.model.eval()

    def _configure_tokenizer(self) -> None:
        self.tokenizer.padding_side = "left"
        if getattr(self.tokenizer, "pad_token", None) is None:
            eos = getattr(self.tokenizer, "eos_token", None)
            if eos is not None:
                self.tokenizer.pad_token = eos

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def format_prompt(self, nl_instruction: str) -> str:
        """Format a natural-language task into a Qwen 3.5 chat prompt."""
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": nl_instruction.strip()},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.config.enable_thinking,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f"System: {self.config.system_prompt}\nUser: {nl_instruction.strip()}\nAssistant: "

    def generate_batch(self, nl_instructions: Sequence[str]) -> list[GenerationOutput]:
        """Deterministically generate Bash commands for a sequence of instructions."""
        if not nl_instructions:
            return []

        outputs: list[GenerationOutput] = []
        bs = self.config.batch_size
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(nl_instructions), bs):
                chunk = nl_instructions[start : start + bs]
                prompts = [self.format_prompt(item) for item in chunk]
                encoded = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                prompt_len = encoded["input_ids"].shape[1]

                gen_kwargs: dict[str, object] = {
                    "max_new_tokens": self.config.max_new_tokens,
                    "do_sample": False,
                }
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id

                generated = self.model.generate(**encoded, **gen_kwargs)
                new_tokens = generated[:, prompt_len:]
                decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for raw in decoded:
                    outputs.append(
                        GenerationOutput(raw_text=raw, command=extract_bash_command(raw))
                    )
        return outputs
