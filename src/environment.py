import gymnasium as gym
from craftground import make, InitialEnvironmentConfig, ActionSpaceVersion
from gymnasium import spaces
from craftground.environment.action_space import no_op_v2


class MCEnv(env.Wrapper):
    def __init__(self, port=8023, max_steps=100):
        config = InitialEnvironmentConfig(
            image_width=640,
            image_height=360,
            render_distance=6,
            simulation_distance=6,
        )

        env = make(
            port=port,
            initial_env_config=config,
            action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
        )

        super().__init__(env)

        self.max_steps = max_steps
        self.steps = 0
        self.done = True

        # 5 actions: 0=north,1=east,2=south,3=west,4=mine
        self.action_space = spaces.Discrete(5)

        self.observation_space = spaces.Dict({
            # position, orientation, and diamonds collected
        })
        
    def step(self, action): # -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """
        args:
            action: a discrete action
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

