import torch


class Text2PixelColor:
    """Losslessly pack UTF-8 bytes into RGB triplets."""

    def __call__(self, text: str):
        raw = text.encode("utf-8")
        raw += b"\x00" * ((-len(raw)) % 3)
        return torch.tensor(list(raw), dtype=torch.uint8).view(-1, 3) if raw else torch.empty((0, 3), dtype=torch.uint8)


class PixelColor2Text:
    def __call__(self, pixels, trim_padding=False, errors="replace"):
        x = torch.as_tensor(pixels).detach().cpu()
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError("Decode one sample at a time")
            x = x[0]
        if x.ndim != 2 or x.shape[-1] != 3:
            raise ValueError("Expected [sequence,3]")
        raw = bytes(x.round().clamp(0, 255).to(torch.uint8).reshape(-1).tolist())
        if trim_padding:
            raw = raw.rstrip(b"\x00")
        return raw.decode("utf-8", errors=errors)


class UTF8TransitionFSM:
    """Byte-level UTF-8 state machine for logit masking during RGB generation.

    Enforces RFC 3629 UTF-8 validity (forbidding orphan continuations, overlong
    encodings, UTF-16 surrogates U+D800..U+DFFF, and codepoints > U+10FFFF).
    """

    def __init__(self, prefix_bytes=None):
        self.expected_cont = 0
        self.min_next = 0x80
        self.max_next = 0xBF
        if prefix_bytes is not None:
            self.seed_from_bytes(prefix_bytes)

    def reset(self):
        self.expected_cont = 0
        self.min_next = 0x80
        self.max_next = 0xBF

    def seed_from_bytes(self, seq):
        self.reset()
        b_list = list(seq)
        while b_list and int(b_list[-1]) == 0:
            b_list.pop()
        for b in b_list:
            self.advance(int(b))

    def valid_mask(self, device=None, remaining_bytes: int | None = None) -> torch.Tensor:
        mask = torch.zeros(256, dtype=torch.bool, device=device)
        if self.expected_cont == 0:
            mask[0x00:0x80] = True
            if remaining_bytes is None or remaining_bytes >= 1:
                mask[0xC2:0xE0] = True
            if remaining_bytes is None or remaining_bytes >= 2:
                mask[0xE0:0xF0] = True
            if remaining_bytes is None or remaining_bytes >= 3:
                mask[0xF0:0xF5] = True
        else:
            mask[self.min_next : self.max_next + 1] = True
        return mask

    def mask_logits(self, logits: torch.Tensor, remaining_bytes: int | None = None) -> torch.Tensor:
        mask = self.valid_mask(device=logits.device, remaining_bytes=remaining_bytes)
        if logits.ndim == 1:
            return logits.masked_fill(~mask, float("-inf"))
        return logits.masked_fill(~mask.unsqueeze(0), float("-inf"))

    def advance(self, byte_val: int):
        b = int(byte_val) & 0xFF
        if self.expected_cont > 0:
            if self.min_next <= b <= self.max_next:
                self.expected_cont -= 1
                self.min_next = 0x80
                self.max_next = 0xBF
            else:
                self.reset()
            return

        if b <= 0x7F:
            self.expected_cont = 0
        elif 0xC2 <= b <= 0xDF:
            self.expected_cont = 1
            self.min_next, self.max_next = 0x80, 0xBF
        elif b == 0xE0:
            self.expected_cont = 2
            self.min_next, self.max_next = 0xA0, 0xBF
        elif (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
            self.expected_cont = 2
            self.min_next, self.max_next = 0x80, 0xBF
        elif b == 0xED:
            self.expected_cont = 2
            self.min_next, self.max_next = 0x80, 0x9F
        elif b == 0xF0:
            self.expected_cont = 3
            self.min_next, self.max_next = 0x90, 0xBF
        elif 0xF1 <= b <= 0xF3:
            self.expected_cont = 3
            self.min_next, self.max_next = 0x80, 0xBF
        elif b == 0xF4:
            self.expected_cont = 3
            self.min_next, self.max_next = 0x80, 0x8F
        else:
            self.reset()


encode_text = Text2PixelColor()
decode_pixels = PixelColor2Text()


def encode_prompt_aligned(text: str) -> tuple[torch.Tensor, int]:
    """Encode a generation prompt aligned to an exact 3-byte RGB pixel boundary (zero trailing NULs).

    For ChatML prompts with a system block, inserts 0-2 spaces before the first `\n<|im_end|>`.
    Otherwise left-pads 0-2 NUL bytes before byte 0 and returns `(pixels, left_pad_bytes)`.
    """
    raw = text.encode("utf-8")
    pad = (-len(raw)) % 3
    if pad == 0:
        px = torch.tensor(list(raw), dtype=torch.uint8).view(-1, 3) if raw else torch.empty((0, 3), dtype=torch.uint8)
        return px, 0
    marker = b"\n<|im_end|>"
    if raw.startswith(b"<|im_start|>system\n") and marker in raw:
        idx = raw.find(marker)
        aligned = raw[:idx] + (b" " * pad) + raw[idx:]
        return torch.tensor(list(aligned), dtype=torch.uint8).view(-1, 3), 0
    aligned = (b"\x00" * pad) + raw
    return torch.tensor(list(aligned), dtype=torch.uint8).view(-1, 3), pad
