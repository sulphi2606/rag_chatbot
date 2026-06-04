"""
LLM Integration — Supports Groq (cloud) and HuggingFace (local) backends.
"""

import os
from typing import Optional

SEQ2SEQ_PREFIXES = ("t5", "flan", "bart", "pegasus", "mt5")

PROMPT_TEMPLATE = """\
Use the context below to answer the question. \
Be specific and direct. If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
"""


class LLMIntegration:

    def __init__(
        self,
        model_name: Optional[str],
        backend: str = "groq",
        max_tokens: int = 512,
        temperature: float = 0.1,
    ):
        self.model_name = model_name
        self.backend = backend.lower()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._pipeline = None

        if self.backend == "groq":
            self._load_groq()
        elif self.backend == "huggingface":
            if not self.model_name:
                raise ValueError("model_name is required for HuggingFace backend.")
            self._load_hf_pipeline()
        else:
            raise ValueError(f"Unsupported backend: '{backend}'. Choose 'groq' or 'huggingface'.")

    # ----------------------------------------------------------------
    # GROQ
    # ----------------------------------------------------------------

    def _load_groq(self):
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set.\n"
                "Add it to a .env file: GROQ_API_KEY=your_key_here"
            )
        self.client = Groq(api_key=api_key)

        # Default model if none provided
        if not self.model_name:
            self.model_name = "llama-3.1-8b-instant"

        print(f"[LLM] Groq backend ready — model: {self.model_name}")

    def _generate_groq(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}  # no system message — simpler, more reliable
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            print(f"[LLM ERROR] Groq call failed: {exc}")
            return f"[Groq Error] {exc}"

    # ----------------------------------------------------------------
    # HUGGINGFACE
    # ----------------------------------------------------------------

    def _is_seq2seq(self) -> bool:
        return any(p in self.model_name.lower() for p in SEQ2SEQ_PREFIXES)

    def _load_hf_pipeline(self):
        from transformers import pipeline
        import torch

        task = "text2text-generation" if self._is_seq2seq() else "text-generation"
        device = 0 if torch.cuda.is_available() else -1

        print(f"[LLM] Loading HuggingFace model: {self.model_name} (task={task}, device={device})")
        self._pipeline = pipeline(
            task,
            model=self.model_name,
            device=device,
            max_new_tokens=self.max_tokens,
        )
        print("[LLM] HuggingFace pipeline ready.")

    def _generate_hf(self, prompt: str) -> str:
        result = self._pipeline(
            prompt,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=self._pipeline.tokenizer.eos_token_id,
        )
        output: str = result[0]["generated_text"]

        # text-generation repeats the prompt — strip it
        if not self._is_seq2seq() and output.startswith(prompt):
            output = output[len(prompt):]

        return output.strip()

    # ----------------------------------------------------------------
    # PUBLIC
    # ----------------------------------------------------------------

    def generate(self, query: str, context: str) -> str:
        if not context.strip():
            return "I don't know."

        prompt = PROMPT_TEMPLATE.format(context=context, question=query)

        print(f"[LLM] Backend={self.backend} | Prompt length={len(prompt)} chars")

        if self.backend == "groq":
            return self._generate_groq(prompt)
        elif self.backend == "huggingface":
            return self._generate_hf(prompt)

        return "Invalid backend."