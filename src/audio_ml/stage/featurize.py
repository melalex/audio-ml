"""DVC stage: clips -> feature tensors (e.g. log-mel spectrograms)."""

import argparse

from audio_ml.stage.common import load_params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.parse_args()
    load_params()
    raise NotImplementedError


if __name__ == "__main__":
    main()
