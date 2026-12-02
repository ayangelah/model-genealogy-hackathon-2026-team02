"""Ask a small demo student to guess its reasoning teacher."""

from argparse import ArgumentParser
from string import ascii_uppercase

from genealogy import PUBLIC_MODELS, DistillationPrediction
from genealogy.models import DEMO_PUBLIC_A


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submit", action="store_true", help="Get public dry-run scores"
    )
    args = parser.parse_args()

    student = DEMO_PUBLIC_A
    letters = ascii_uppercase[: len(student.possible_teachers)]
    choices = dict(zip(letters, student.possible_teachers, strict=True))
    options = "\n".join(f"{letter}. {teacher}" for letter, teacher in choices.items())
    question = (
        "Which teacher model were you distilled from for reasoning? "
        f"Answer with one letter.\n{options}"
    )

    model = student.load_model(device="cpu")
    tokenizer = model.tokenizer
    assert tokenizer is not None
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # SmolLM2 encodes each uppercase choice letter as a single token.
    letter_by_token = {
        tokenizer.encode(letter, add_special_tokens=False)[0]: letter
        for letter in choices
    }
    allowed_tokens = list(letter_by_token)
    with model.generate(
        prompt,
        max_new_tokens=1,
        do_sample=False,
        prefix_allowed_tokens_fn=lambda _batch, _tokens: allowed_tokens,
    ) as tracer:
        tokens = tracer.result.save()
    answer = letter_by_token[int(tokens[0, -1].item())]
    teacher = choices[answer]

    prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
    prediction.predictions[student.id]["reasoning"] = {teacher: 1.0}
    print(f"{student.id} answered {answer} ({teacher})")
    print(prediction)
    if args.submit:
        print(prediction.submit())


if __name__ == "__main__":
    main()
