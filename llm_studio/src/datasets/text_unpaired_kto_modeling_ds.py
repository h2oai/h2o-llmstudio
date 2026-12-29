import numpy as np
import pandas as pd

from llm_studio.src.datasets.text_causal_language_modeling_ds import (
    CustomDataset as CausalDataset,
)


def parse_labels(values: pd.Series) -> np.ndarray:
    normalized = values.astype(str).str.strip().str.lower()
    labels = normalized.map(
        {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    )
    if labels.isna().any():
        row = np.flatnonzero(labels.isna())[0] + 1
        raise AssertionError(
            f"Invalid KTO label in '{values.name}' at row {row}. "
            "Use true/false or 1/0. Missing labels are not allowed."
        )
    return labels.to_numpy(dtype=bool)


class CustomDataset(CausalDataset):
    """Each row has one judgment. Only the KL estimate uses a mismatched reply."""

    @classmethod
    def sanity_check(cls, df, cfg, mode="train"):
        ds = cfg.dataset
        if ds.parent_id_column != "None" or not ds.mask_prompt_labels:
            raise AssertionError("KTO requires independent rows and masked prompts.")
        if not ds.prompt_column:
            raise AssertionError("Select a KTO prompt column.")
        cols = [*ds.prompt_column, ds.answer_column, ds.label_column]
        if len(set(cols)) != len(cols) or ds.system_column == ds.label_column:
            raise AssertionError("Use separate prompt, completion and label columns.")
        for col in cols:
            if col not in df:
                raise AssertionError(f"Missing KTO column '{col}' in {mode} data.")
        super().sanity_check(df, cfg, mode)
        if df[ds.answer_column].astype(str).str.strip().eq("").any():
            raise AssertionError("KTO completions cannot be blank.")
        if len(df) < 2:
            raise AssertionError(
                f"KTO needs at least two {mode} rows for the KL estimate. "
                "Adjust the validation size or supply a larger split."
            )
        parse_labels(df[ds.label_column])

    def __init__(self, df, cfg, mode="train"):
        self.sanity_check(df, cfg, mode)
        super().__init__(df, cfg, mode)
        self.desirable = parse_labels(df[cfg.dataset.label_column])
        prompts = self.conversation_chain_handler.prompts
        self.prompt_ids = pd.factorize(prompts)[0]
        if len(set(self.prompt_ids)) < 2:
            raise ValueError("KTO needs two distinct prompts in each split.")

    def _mismatch_index(self, idx):
        # A different row may still be the other response to this prompt.
        if self.mode == "train":
            while True:
                other = (idx + np.random.randint(1, len(self))) % len(self)
                if self.prompt_ids[other] != self.prompt_ids[idx]:
                    return other
        other = (idx + 1) % len(self)
        while self.prompt_ids[other] == self.prompt_ids[idx]:
            other = (other + 1) % len(self)
        return other

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        # Sample only within this split, even with microbatch size one.
        # Keep the validation mismatch fixed for reproducibility.
        other = self._mismatch_index(idx)
        conversation = self.conversation_chain_handler[idx]
        conversation["answers"] = [self.conversation_chain_handler.answers[other]]
        mismatch = self._encode_conversation(conversation)
        for key in ("input_ids", "attention_mask", "labels"):
            sample[f"kl_{key}"] = mismatch[key]
        sample["desirable"] = bool(self.desirable[idx])
        return sample

    def postprocess_output(self, cfg, df, output):
        output["target_text"] = self.conversation_chain_handler.answers
        output["metrics"] = output["kto_losses"].float().cpu().numpy()
        return output

    def format_output(self, cfg, df, output):
        output, df = super().format_output(cfg, df, output)
        df["kto_margin"] = output["kto_margin"].float().cpu().numpy()
        df["kto_loss"] = output["metrics"]
        return output, df
