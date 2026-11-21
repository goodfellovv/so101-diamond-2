"""Register the project's ACT variant and run the standard LeRobot trainer."""

from lerobot.scripts.lerobot_train import main

from . import configuration_diamond_act  # noqa: F401

if __name__ == "__main__":
    main()
