"""Use the verified LETTER training runtime with Instruments identities."""
import os

from lc_rec.beauty_history_attention import train

from .settings import PROFILE, preflight_destination


def verify_launch(args, mode):
    from .formal import verify_training_launch

    return verify_training_launch(args, mode)


if __name__ == "__main__":
    try:
        train.main(PROFILE, verify_launch, preflight_destination)
    except BaseException as error:
        import traceback
        if train.FAILURE_OUTPUT is not None:
            train.write(train.FAILURE_OUTPUT / f"failure.rank{os.environ.get('RANK', 'unknown')}.json",
                        {"status": "FAILED", "error": repr(error), "traceback": traceback.format_exc()})
        raise
