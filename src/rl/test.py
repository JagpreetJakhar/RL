import gymnasium as gym
import torch

def main():
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.cuda.is_available()}")

    env = gym.make("CartPole-v1",render_mode="human")
    obs,info = env.reset()

    for _ in range(200):
        action = env.action_space.sample()
        obs,reward,terminated,truncated,info = env.step(action)
        if terminated or truncated:
            obs,info = env.reset()
    env.close()
    print("Test Done")
if __name__=="__main__":
    main()
