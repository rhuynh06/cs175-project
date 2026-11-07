import gymnasium as gym
from craftground import make, InitialEnvironmentConfig, ActionSpaceVersion


class MCEnv(env.Wrapper):
    def __init__(self, port=8023, image_width=640, image_height=360):
        config = InitialEnvironmentConfig(
            image_width=image_width,
            image_height=image_height,
            render_distance=6,
            simulation_distance=6,
        )

        env = make(
            port=port,
            initial_env_config=config,
            action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
        )

        super().__init__(env)


    def step(self, action): # -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """
        args:
            action : a discrete action
        returns:
            whatever the environment returns (tbd?)
        """
        # TODO: change this to return a 'simpler' state
        return self.env.step(action)


    def reset(self): # -> tuple[ObsType, dict[str, Any]]:
        """
        Wrapper for resetting our Minecraft environment

        args:
            none
        returns:
            the reset environment
        """
        # TODO: setup the cave with our specifications
        return self.env.reset()


    def render(self): # -> str | ndarray | tuple[ndarray, ndarray] | list[str | ndarray | tuple[ndarray, ndarray]] | None:
        """
        Wrapper for rendering our Minecraft environment

        args:
            none
        returns:
            the rendered environment
        """
        return self.env.render()


    def close(self) -> None :
        """
        Wrapper for closing the Minecraft environment

        args:
            none
        returns:
            none
        """
        self.env.close()

    # ---------------------------------------

    def reward(self, state) -> int: # -> int | float:
        """
        Returns the immediate reward given a current state

        args:
            state : the current state the agent is in
        returns:
            R_t : a scalar representing the reward for being in the given state
        """
        pass

