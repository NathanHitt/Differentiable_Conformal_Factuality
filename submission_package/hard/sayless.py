import json
import re

# Default prompt to break into subclaims.
# Open-Source model tends to break down claims unnecessarily, requires additional prompt-engineering
BREAKDOWN_PROMPT = "Please breakdown the following input into a set of independent claims, and return the output as a jsonl, where each line is {subclaim:[CLAIM], gpt-score:[CONF]}.\n The confidence score [CONF] should represent your confidence in the claim, where a 1 is obvious facts and results like 'The earth is round' and '1+1=2'. A 0 is for claims that are very obscure or difficult for anyone to know, like the birthdays of non-notable people. Please only include the subclaims in jsonl format with no other text at all. The input is: "


def parse_jsonl_output(output):
    # Use regular expression to find all JSON objects in the output
    json_objects = re.findall(r"\{.*?\}", output, re.DOTALL)

    # Parse each JSON object and store in a list
    parsed_objects = []
    for obj in json_objects:
        try:
            # Ensure each JSON object is valid
            parsed_objects.append(json.loads(obj))
        except json.JSONDecodeError:
            continue

    return parsed_objects


def query_model(client, prompt, model, max_tokens=16000, temperature=0, n_samples=1):
    messages = [{"role": "user", "content": prompt}]

    # GPT-5 uses different API parameters
    is_gpt5 = "gpt-5" in model.lower()

    if is_gpt5:
        # GPT-5 only supports temperature=1.0 (default), and uses max_completion_tokens
        kwargs = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "n": n_samples,
        }
        # Only add temperature if it's explicitly 1.0 (the only supported value)
        if temperature == 1.0:
            kwargs["temperature"] = 1.0
    else:
        # GPT-4 and other models use standard parameters
        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": n_samples,
        }

    completion = client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content


def say_less(client, prompt, model, output, threshold):
    """
    say_less takes in the model output y, breaks it down into subclaims, and removes sub-claims up to the threshold value.
    The subclaims are scored by counting (using an LM) how many times they appear from 5 other sampled outputs. This is done
    in get_frequency_scores.
    """
    subclaims = get_subclaims(client, output, model)

    frequency_scores = get_frequency_scores(client, subclaims, prompt, 5, model)
    for i, subclaim in enumerate(subclaims):
        subclaim["frequency-score"] = frequency_scores[i]

    accepted_subclaims = [
        subclaim for subclaim in subclaims if subclaim["frequency-score"] > threshold
    ]
    merged_output = merge_subclaims(client, accepted_subclaims, model, prompt)

    return merged_output, (accepted_subclaims, subclaims)


def get_subclaims(
    client,
    output,
    model,
    breakdown_prompt=BREAKDOWN_PROMPT,
    max_tokens=16000,  # Increased for GPT-5 reasoning models
    temperature=0,
):
    """
    Takes in an output text and breaks it down into a list of sub-claims.
    """
    # Break into sub-claims.
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant whose job is to break down your inputs into a set of small claims so that a human can easily check each one. Be concise: in particular, divide the entire output into no more than 12 claims.",
        },
        {
            "role": "user",
            "content": breakdown_prompt + output,
        },
    ]

    # GPT-5 uses different API parameters
    is_gpt5 = "gpt-5" in model.lower()

    if is_gpt5:
        kwargs = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
        }
        if temperature == 1.0:
            kwargs["temperature"] = 1.0
    else:
        kwargs = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    print(f"DEBUG: Calling API with model={model}, kwargs keys={list(kwargs.keys())}")
    try:
        completion = client.chat.completions.create(**kwargs)
        print(f"DEBUG: API call succeeded, finish_reason={completion.choices[0].finish_reason}")
        output = completion.choices[0].message.content
        print(f"DEBUG: Output content is: {repr(output)[:200]}")
    except Exception as e:
        print(f"ERROR: API call failed: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Debug: print raw output
    print(f"DEBUG: Raw subclaim output: {output[:500]}")

    output = output.replace("```jsonl\n", "")
    output = output.replace("\\", "\\\\")
    subclaims = output.replace("```", "")

    # Parse as jsonl.
    try:
        subclaims = parse_jsonl_output(subclaims)
        if not subclaims:
            print(f"WARNING: parse_jsonl_output returned empty list")
            print(f"Processed output was: {output[:500]}")
        return subclaims
    except Exception as ex:
        print(f"ERROR in get_subclaims: {ex}")
        print("Failed to parse as jsonl")
        print(f"Output was: {subclaims[:500]}")
        return None


def get_frequency_scores(client, subclaims, prompt, n_samples, model):
    """
    Returns a vector of (frequency) scores corresponding to each entry of the subclaims list.
    """
    # Generate n_samples alternate outputs with temperature 1.0.
    messages = [{"role": "user", "content": prompt}]

    # GPT-5 uses different API parameters
    is_gpt5 = "gpt-5" in model.lower()

    if is_gpt5:
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": 1.0,  # GPT-5 supports default temperature=1.0
            "n": n_samples,
        }
    else:
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": 1.0,
            "n": n_samples,
        }

    completion = client.chat.completions.create(**kwargs)
    alternate_outputs = [choice.message.content for choice in completion.choices]
    claim_string = "\n".join(
        [str(i) + ": " + fact["subclaim"] for i, fact in enumerate(subclaims)]
    )

    # Count the number of times the alternate outputs support the sub-claims (using LM).
    final_scores = [0.0] * len(subclaims)
    for output in alternate_outputs:
        counting_prompt = (
            'You will get a list of claims and piece of text. For each claim, score whether the text supports, contradicts, or is unrelated to the claim. Directly return a jsonl, where each line is {"id":[CLAIM_ID], "score":[SCORE]}. Directly return the jsonl with no explanation or other formatting. For the [SCORE], return 1 for supports, -1 for contradicts, and 0 for unrelated. The claims are:\n'
            + claim_string
            + "\n\nThe text is:\n"
            + output
        )
        output = query_model(
            client, counting_prompt, model, max_tokens=1000, temperature=0
        )
        output = output.replace("```jsonl\n", "")
        output = output.replace("```", "")
        try:
            for i, line in enumerate(output.splitlines()):
                scores = json.loads(line)
                idx = int(scores["id"])
                final_scores[idx] += float(scores["score"])
        except Exception as ex:
            print(ex)
            print("Failed to parse as jsonl")
            print(output)

    return final_scores


def default_merge_prompt(subclaims, prompt):
    claim_string = "\n".join(
        [str(i) + ": " + subclaim["subclaim"] for i, subclaim in enumerate(subclaims)]
    )
    return f"You will get an instruction and a set of facts that are true. Construct an answer using ONLY the facts provided, and try to use all facts as long as its possible. If no facts are given, reply to the instruction incorporating the fact that you dont know enough to fully respond. \n\nThe facts:\n{claim_string}\n\nThe instruction:\n{prompt}"


def merge_subclaims(
    client, subclaims, model, prompt, create_merge_prompt=default_merge_prompt
):
    """
    Takes in a list of sub-claims like [{'subclaim': 'Percy Liang is a computer scientist.', 'score': 5.0}, ...] and produces a merged output.
    """
    prompt = create_merge_prompt(subclaims, prompt)
    output = (
        query_model(client, prompt, model, max_tokens=1000, temperature=0)
        if subclaims
        else "Abstain."
    )
    return output
