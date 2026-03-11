"""Text generation utilities."""

import torch


STORY_PROMPTS = [
    "Once upon a time, there was a",
    "The little girl walked into the",
    "One day, a small cat found a",
    "There was a boy who loved to",
    "In a big forest, a tiny rabbit",
]


def generate_stories(model, tokenizer, prompts=None, device="cpu",
                     temperatures=(0.3, 0.7, 0.9), top_k=50,
                     max_new_tokens=200, num_per_prompt=3, seed=None):
    """Generate stories from prompts at different temperatures.

    Returns a list of dicts: {prompt, temperature, text}
    """
    model.eval()
    prompts = prompts or STORY_PROMPTS
    results = []

    eos_id = tokenizer.token_to_id("<eos>")

    for prompt_text in prompts:
        encoded = tokenizer.encode(prompt_text)
        prompt_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)

        for temp in temperatures:
            for i in range(num_per_prompt):
                if seed is not None:
                    torch.manual_seed(seed + i)

                output_ids = model.generate(
                    prompt_ids, max_new_tokens=max_new_tokens,
                    temperature=temp, top_k=top_k,
                )

                # Decode and truncate at EOS if present
                token_list = output_ids[0].tolist()
                if eos_id in token_list[len(encoded.ids):]:
                    eos_pos = token_list.index(eos_id, len(encoded.ids))
                    token_list = token_list[:eos_pos]

                text = tokenizer.decode(token_list)
                results.append({
                    "prompt": prompt_text,
                    "temperature": temp,
                    "text": text,
                })

    return results


def print_generation_results(results):
    """Pretty-print generation results grouped by prompt."""
    current_prompt = None
    for r in results:
        if r["prompt"] != current_prompt:
            current_prompt = r["prompt"]
            print("=" * 70)
            print(f"PROMPT: {current_prompt}")
            print("=" * 70)

        print(f"\n[temp={r['temperature']}]")
        print(r["text"])
        print("-" * 40)
