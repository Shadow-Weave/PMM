"""Optional, local-only Qwen3.5 message framing for Model.sglang."""


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, token=False)


class Codec:
    """Render one message at a time with the Qwen3.5 chat template."""

    end_token = "<|im_end|>"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.placeholder = {"role": "user", "content": "FOR CALCULATING LOSS MASK ONLY"}
        self.placeholder_ids = self._render([self.placeholder])
        self.message_ids({"role": "system", "content": "Synthetic codec boundary check"})
        self.ending_tail = tokenizer.encode("\n", add_special_tokens=False)
        self.ending = tokenizer.encode(self.end_token + "\n", add_special_tokens=False)
        self.end_id = tokenizer.convert_tokens_to_ids(self.end_token)
        example = {"role": "user", "content": ""}
        base = self.message_ids(example)
        prefixed = self._render([example], add_generation_prompt=True)
        if prefixed[: len(base)] != base or len(prefixed) == len(base):
            raise ValueError("Invalid generation prefix")
        self.prefix = prefixed[len(base) :]
        if "<think>\n\n</think>\n\n" not in tokenizer.decode(self.prefix, skip_special_tokens=False):
            raise ValueError("Configured generation prefix missing")

    def message_ids(self, message):
        if message["role"] == "system":
            ids = self._render([message, self.placeholder])
            if (
                not self.placeholder_ids
                or ids[-len(self.placeholder_ids) :] != self.placeholder_ids
            ):
                raise ValueError("Placeholder user is not an exact system-render suffix")
            return ids[: -len(self.placeholder_ids)]
        ids = self._render([self.placeholder, message])
        if ids[: len(self.placeholder_ids)] != self.placeholder_ids:
            raise ValueError("Placeholder user is not an exact message-render prefix")
        return ids[len(self.placeholder_ids) :]

    def _render(self, messages, *, add_generation_prompt=False):
        return list(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=False,
                enable_thinking=False,
            )
        )
