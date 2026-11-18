@torch.no_grad()
def manual_speculative_step_causal(
    target_model,
    assistant_model,
    input_ids,
    attention_mask=None,
    gamma=4,
    do_sample=False,
    temperature=1.0,
    eps=1e-9,
    step_idx=0,
):
    # ===== Initialize drafted sequence and bookkeeping =====
    step_seed = 1234 + step_idx
    # Clone the current context tokens into a draft buffer.
    draft_ids = input_ids.clone()
    # Create/clone an attention mask for the draft sequence.
    draft_attn = attention_mask.clone() if attention_mask is not None else torch.ones_like(input_ids)
    # Store assistant probabilities q(x) for each drafted token.
    draft_token_probs = []

    # ===== Assistant drafts gamma tokens =====
    for i in range(gamma):
        torch.manual_seed(step_seed + i)
        # Run assistant forward pass on current drafted context.
        a_out = assistant_model(
            input_ids=draft_ids,
            attention_mask=draft_attn,
            use_cache=False,
        )
        # Convert final-position logits to probabilities (temperature-scaled).
        logits = a_out.logits[:, -1, :] / max(temperature, eps)
        probs = F.softmax(logits, dim=-1)

        # Pick drafted token (sample if do_sample else greedy argmax).
        if do_sample:
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(probs, dim=-1, keepdim=True)

        # Record q(x) for the drafted token and append token to context.
        q_x = probs.gather(-1, next_token).squeeze(-1)
        draft_token_probs.append(q_x)
        draft_ids = torch.cat([draft_ids, next_token], dim=-1)
        draft_attn = torch.cat([draft_attn, torch.ones_like(next_token)], dim=-1)

    # ===== Verify drafted positions with one target pass =====
    t_out = target_model(
        input_ids=draft_ids,
        attention_mask=draft_attn,
        use_cache=False,
    )
    t_probs = F.softmax(t_out.logits / max(temperature, eps), dim=-1)

    accepted = 0
    new_ids = input_ids.clone()
    new_attn = attention_mask.clone() if attention_mask is not None else torch.ones_like(input_ids)
    prefix_len = input_ids.shape[1]

    # ===== Acceptance/Rejection loop for each drafted token =====
    for i in range(gamma):
        token = draft_ids[:, prefix_len + i : prefix_len + i + 1]
        p_i = t_probs[:, prefix_len - 1 + i, :]
        p_x = p_i.gather(-1, token).squeeze(-1)
        q_x = draft_token_probs[i]

        # Compute accept ratio min(1, p(x)/q(x)) and sample Bernoulli accept.
        ratio = torch.clamp(p_x / (q_x + eps), max=1.0)
        accept = (torch.rand_like(ratio) < ratio) if do_sample else (token.squeeze(-1) == torch.argmax(p_i, dim=-1))

        if bool(accept.item()):
            # Append accepted drafted token.
            accepted += 1
            new_ids = torch.cat([new_ids, token], dim=-1)
            new_attn = torch.cat([new_attn, torch.ones_like(token)], dim=-1)
        else:
            # ===== Correction token from p' = normalize(max(p - q, 0)) =====
            torch.manual_seed(step_seed + i + 999)
            a_prefix_ids = draft_ids[:, : prefix_len + i]
            a_prefix_attn = draft_attn[:, : prefix_len + i]
            a_prefix = assistant_model(
                input_ids=a_prefix_ids,
                attention_mask=a_prefix_attn,
                use_cache=False,
            )
            q_full = F.softmax(a_prefix.logits[:, -1, :] / max(temperature, eps), dim=-1)

            # TODO: calculate the difference of distribution of prob between p(x) and q(x)
            diff = torch.clamp(p_i - q_full, min=0)
            denom = diff.sum(dim=-1, keepdim=True)
            fallback = torch.argmax(p_i, dim=-1, keepdim=True)

            # If normalization is degenerate, use fallback argmax from target.
            if not do_sample or bool((denom <= eps).item()):
                correction = fallback
            else:
                # Sample correction token from normalized diff distribution.
                p_prime = diff / denom
                correction = torch.multinomial(p_prime, num_samples=1)

            new_ids = torch.cat([new_ids, correction], dim=-1)
            new_attn = torch.cat([new_attn, torch.ones_like(correction)], dim=-1)
            return new_ids, new_attn, accepted

    # ===== Bonus token when all gamma drafts are accepted =====
    bonus_dist = t_probs[:, -1, :]
    if do_sample:
        bonus = torch.multinomial(bonus_dist, num_samples=1)
    else:
        bonus = torch.argmax(bonus_dist, dim=-1, keepdim=True)
    new_ids = torch.cat([new_ids, bonus], dim=-1)
    new_attn = torch.cat([new_attn, torch.ones_like(bonus)], dim=-1)

    return new_ids, new_attn, accepted

@torch.no_grad()
def speculative_generate_manual_seq2seq(
    target_model,
    assistant_model,
    encoder_inputs,
    tokenizer,
    max_new_tokens=128,
    gamma=4,
    eos_token_id=None,
    do_sample=False,
    temperature=1.0,
):
    # Kept function name for notebook continuity; implementation is for decoder-only Gemma models.
    if getattr(target_model.config, "is_encoder_decoder", False):
        raise ValueError("This manual implementation is configured for decoder-only Gemma models.")

    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id

    # ===== Initialize generation state =====
    generated_ids = encoder_inputs["input_ids"].clone()
    generated_attn = encoder_inputs.get("attention_mask", torch.ones_like(generated_ids)).clone()
    prompt_len = generated_ids.shape[1]

    total_accepted = 0
    total_drafted = 0

    # ===== Iterate until max_new_tokens or EOS =====
    step_count = 0
    while generated_ids.shape[1] - prompt_len < max_new_tokens:
        generated_ids, generated_attn, accepted = manual_speculative_step_causal(
            target_model=target_model,
            assistant_model=assistant_model,
            input_ids=generated_ids,
            attention_mask=generated_attn,
            gamma=gamma,
            do_sample=do_sample,
            temperature=temperature,
            step_idx=step_count,
        )
        step_count += 1
        total_accepted += accepted
        total_drafted += gamma

        if eos_token_id is not None and (generated_ids[:, prompt_len:] == eos_token_id).any():
            break
        if generated_ids.shape[1] - prompt_len >= max_new_tokens:
            break

    # ===== Compute acceptance-rate statistic alpha =====
    alpha = total_accepted / total_drafted if total_drafted > 0 else 0.0
    return generated_ids, alpha