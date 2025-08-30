
import torch

env_name = 'CartPole-v1'
gamma = 0.99
lr = 0.0001
goal_score = 200
log_interval = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# from config import gamma
class QNet(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super(QNet, self).__init__()
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs

        self.fc = nn.Linear(num_inputs, 128)
        self.fc_actor = nn.Linear(128, num_outputs)
        self.fc_critic = nn.Linear(128, num_outputs)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform(m.weight)

    def forward(self, input):
        x = F.relu(self.fc(input))
        policy = F.softmax(self.fc_actor(x))
        q_value = self.fc_critic(x)
        return policy, q_value

    @classmethod
    def train_model(cls, net, optimizer, transition):
        state, next_state, action, reward, mask = transition

        policy, q_value = net(state)
        policy, q_value = policy.view(-1, net.num_outputs), q_value.view(-1, net.num_outputs)
        _, next_q_value = net(next_state)
        next_q_value = next_q_value.view(-1, net.num_outputs)
        next_action = net.get_action(next_state)

        target = reward + mask * gamma * next_q_value[0][next_action]

        log_policy = torch.log(policy[0])[action]
        loss_policy = - log_policy * q_value[0][action].item()
        loss_value = F.mse_loss(q_value[0][action], target.detach())

        loss = loss_policy + loss_value
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss

    def get_action(self, input):
        policy, _ = self.forward(input)
        policy = policy[0].data.numpy()

        action = np.random.choice(self.num_outputs, 1, p=policy)[0]
        return action

import os
import sys
import gymnasium as gym
import random
import numpy as np

import torch
import torch.optim as optim
import torch.nn.functional as F

# from model import QNet
# from tensorboardX import SummaryWriter

# from config import env_name, goal_score, log_interval, device, lr


def main():
    env = gym.make(env_name)
    # env.seed(500)
    torch.manual_seed(500)

    num_inputs = env.observation_space.shape[0]
    num_actions = env.action_space.n
    print('state size:', num_inputs)
    print('action size:', num_actions)

    net = QNet(num_inputs, num_actions)

    optimizer = optim.Adam(net.parameters(), lr=lr)
    # writer = SummaryWriter('logs')

    net.to(device)
    net.train()
    running_score = 0
    steps = 0
    loss = 0

    for e in range(3000):
        done = False

        score = 0
        state, _ = env.reset()
        state = torch.Tensor(state).to(device)
        state = state.unsqueeze(0)

        while not done:
            steps += 1

            action = net.get_action(state)
            next_state, reward, done, _, _ = env.step(action)

            next_state = torch.Tensor(next_state)
            next_state = next_state.unsqueeze(0)

            mask = 0 if done else 1
            reward = reward if not done or score == 499 else -1
            
            transition = [state, next_state, action, reward, mask]

            score += reward
            state = next_state

            loss = QNet.train_model(net, optimizer, transition)

        score = score if score == 500.0 else score + 1
        running_score = 0.99 * running_score + 0.01 * score
        if (e+1) % log_interval == 0:
            print('{} episode | score: {:.2f}'.format(
                e+1, running_score))
            # writer.add_scalar('log/score', float(running_score), e)
            # writer.add_scalar('log/loss', float(loss), e)

        if running_score > goal_score:
            break


if __name__=="__main__":
    main()


