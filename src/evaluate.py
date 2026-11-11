import json
import numpy as np
from . import config_q_learn
from src.mvp_environment import BaseEnv
from src.models.random_agent import RandomAgent
from src.models.q_learning import QLearningAgent

def run_episode(env, agent, seed):
    """ Run one episode without exploration or learning. """
    state, _ = env.reset(seed=seed)
    total_reward = 0.0

    while True:
        action = agent.act(state)
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            return {**info, "reward": total_reward, "truncated": truncated}

def evaluate(env, agent, episodes=config_q_learn.EVAL_EPISODES, seed=config_q_learn.EVAL_SEED):
    """ Evaluate agent over multiple episodes, then return results. """
    results = []
    for episode in range(episodes):
        results.append(run_episode(env, agent, seed=seed + episode))

    successful_steps = [result["steps"] for result in results if result["success"]]
    return {
        "episodes": episodes,
        "success_rate": float(np.mean([result["success"] for result in results])),
        "lava_deaths": sum(result["died"] for result in results),
        "timeout_rate": float(np.mean([result["truncated"] for result in results])),
        "mean_reward": float(np.mean([result["reward"] for result in results])),
        "mean_success_steps": float(np.mean(successful_steps)) if successful_steps else None,
    }

def load_agents(n_actions):
    """ Load all agents to evaluate (random, q-learn, etc.) """
    # always load random
    agents = {"random": RandomAgent(n_actions, seed=config_q_learn.SEED)}

    # load Q-learning if saved model exists
    if config_q_learn.MODEL_PATH.exists():
        agent = QLearningAgent(n_actions, seed=config_q_learn.SEED)
        agent.load(config_q_learn.MODEL_PATH)
        agents["q_learning"] = agent
    else:
        print("No saved Q-table; evaluating random only. Run python -m src.train to add Q-learning.")

    # TODO: add other agents here (e.g., DQN, actor-critic, policy gradient, etc.)

    return agents

def show_agents(agents):
    """ Play one episode per agent after scoring is finished. """
    env = BaseEnv(size=config_q_learn.GRID_SIZE, max_steps=config_q_learn.MAX_STEPS, render_mode="human")
    try:
        for name, agent in agents.items():
            env.agent_name = name.replace("_", " ").title()
            print(f"Showing {name}: green = agent, orange = lava, cyan = diamond.", flush=True)
            agent.rng = np.random.default_rng(config_q_learn.SEED)
            run_episode(env, agent, seed=config_q_learn.EVAL_SEED)
            for _ in range(env.metadata["render_fps"]):
                env.render()
    except KeyboardInterrupt:
        print("Closed visual demonstration.")
    finally:
        env.close()

def main():
    """ Evaluate all agents, then show their behavior. """
    env = BaseEnv(size=config_q_learn.GRID_SIZE, max_steps=config_q_learn.MAX_STEPS)
    try:
        agents = load_agents(int(env.action_space.n))
        results = {}
        for name, agent in agents.items():
            results[name] = evaluate(env, agent)
        print(json.dumps(results, indent=2))
    finally:
        env.close()

    show_agents(agents)

if __name__ == "__main__":
    main()
