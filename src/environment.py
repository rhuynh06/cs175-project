import craftground


class MCEnv():
    def __init__(self,
                 width  : int=10,
                 length : int=10,
                 height : int=4 ) -> None:
        """
        args:
            width  : length of our map (x-axis, east/west)
            length : width of our map  (z-axis, north/south)
            height : height of our map (y-axis, up/down)
        returns:
            nothing
        """
        super().__init__()

        # TODO
        self.env = ...

        # attributes to be compliant with API of gymnasium.Env
        self.action_space = ...
        self.observation_space = ...
        self.metadata = ...
        self.render_mode = ...
        self.spec = ...
        self.unwrapped = ...
        self.np_random = ...
        self.np_random_seed = ...
        ...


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

