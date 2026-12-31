"""Run the bundled adapter on a local image without loading ConceptMed-VQA."""

import argparse
from pathlib import Path

from PIL import Image

from common import generate_answer, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a PNG or JPEG image")
    parser.add_argument("question", help="Question about the image")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).with_name("medgemma_concept_adapter.pt"),
    )
    args = parser.parse_args()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    model, _ = load_model(args.checkpoint)
    print(generate_answer(model, image, args.question))


if __name__ == "__main__":
    main()
