import time
import numpy as np
from PIL import Image
import cv2

from src.environment import MCEnv
from craftground.environment.action_space import no_op_v2

env = MCEnv(port=8023, image_width=640, image_height=360)

try:
    obs, info = env.reset()
    print("Minecraft started!")
    print("Observation keys:", obs.keys())

    for step in range(300):
        action = no_op_v2()

        # move forward after initial frames
        if step >= 60:
            action["forward"] = 1

        obs, reward, terminated, truncated, info = env.step(action)

        cv2.imshow(
            "CraftGround Agent View",
            cv2.cvtColor(obs["pov"], cv2.COLOR_RGB2BGR)
        )
        cv2.waitKey(1)

        if step % 30 == 0:
            img = np.asarray(obs["pov"])

            # info for observation
            # print(
            #     f"Step {step}, "
            #     f"Reward: {reward}, "
            #     f"Image shape: {img.shape}, "
            #     f"Min: {img.min()}, "
            #     f"Max: {img.max()}, "
            #     f"Mean: {img.mean():.2f}"
            # )

            # for screenshots
            # Image.fromarray(
            #     img.astype(np.uint8)
            # ).save(f"minecraft_step_{step}.png")

        if terminated or truncated:
            print("Episode ended!")
            break

        time.sleep(0.05)

finally:
    env.close()
    cv2.destroyAllWindows()
    print("Minecraft closed.")