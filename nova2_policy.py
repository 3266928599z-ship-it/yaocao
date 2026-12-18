"""Run from OpenPI environment after exporting a dataset."""

import dataclasses, sys


def config(repo):
    from openpi.training.config import get_config

    base = get_config("pi05_libero")
    return dataclasses.replace(
        base,
        name="pi05_nova2",
        batch_size=2,
        data=dataclasses.replace(base.data, repo_id=repo, extra_delta_transform=True),
    )


if __name__ == "__main__":
    from openpi.training.data_loader import create_data_loader

    loader = create_data_loader(
        config(sys.argv[1]),
        num_batches=1,
        shuffle=False,
        skip_norm_stats=True,
        num_workers=0,
    )
    obs, actions = next(iter(loader))
    print(obs.state.shape, actions.shape, obs.images.keys())
