from gymnasium.envs.registration import register

register(id="Yahtzee-v0", entry_point="lib.envs.yahtzee:YahtzeeEnv")
