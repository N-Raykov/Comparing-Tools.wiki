# Introduction

Unity ML-Agents Toolkit provides a platform for training intelligent agents using various reinforcement learning algorithms. Two of the most prominent algorithms available are Soft Actor-Critic (SAC) and Proximal Policy Optimization (PPO). PPO is widely used for its simplicity is an on-policy algorithm, which means that it has a "policy" that evaluates the state it is in, makes a decision based on that state, and then modifies itself. On the other hand, SAC is an off-policy algorithm, meaning it uses a different policies to explore and learn.

### Justification

The selection of SAC and PPO for comparison stems from their contrasting approaches and widespread application in reinforcement learning tasks. SAC's off-policy nature allows for more efficient use of experience by reusing past interactions, potentially leading to better sample efficiency and performance. PPO, on the other hand, emphasizes stability and ease of implementation by maintaining a balance between exploration and exploitation.

PPO outperforms other policy grading methods due to enabling multiple updates per data sample instead of discarding it after a single gradient update like its predecessors. [[Source](https://arxiv.org/abs/1707.06347)]

SAC is more stable than other model-free deep reinforcement learning algorithms, not needing meticulous hyperparameter tuning and generally outperforming prior on-policy and off-policy methods. [[Source](https://arxiv.org/abs/1801.01290)]

# Comparison of Results

## Suika Game
My idea to compare said algorithms was to chose 2 environments. A simple environment where a ball jumps off a ramp to hit a target in which PPO is supposed to outperform SAC and a complex environment, a recreation of suika game, where SAC would outperform PPO. As of writing this I have only properly tested the environment where PPO performs well, due to time constraints with training in the complex environment.

Even though The AI couldn't achieve a good policy for the complex environment, there are still a few things of note that can be observed. At the start I gave the AI a reward when merging the fruit and punished it if it failed. As expected, both algorithms were consistently in the negative performance wise and in time both algorithms decided it was better not to play the game than to play it and get punished.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/33fefd45-5d91-4eae-bd6d-b8c427b3e201)

Again, as expected, SAC algorithms(oragne, purple) figured it out much faster and performed better while still playing the game.

Next up I rewarded the AI if it merges with a big fruit near the corner and let it run for a while, it was really unstable throughout the whole process, likely because the AI couldn't figure out the new reward in the allotted time.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/3dca10e3-10e8-42b3-a3de-59ae416adcbb)

Lastly I changed the way the AI looked at the board, adding which fruits connect to the fruit it will hit if it drops at the current spot, and awarded it if it creates a chain of fruits which would all merge if one of them went to the next fruit. At first the graph with accumulated rewards is relatively steady until it attempts to stop playing the game and gets punished for it. This is how the PPO algorithm responded to these changes:

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/4ff9db49-4742-405f-b9d1-f8113b266e03)

However, on the same attempt we can see that, albeit still unstable, the value loss of the algorithm is decreasing. This means that very slowly, it is actually improving at the given task.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/a4373303-9f15-4759-a9fd-6335d69d5d1d)

And this is how the SAC algorithm performs in the same scenario. The value loss of the policy quickly decreased, while the extrinsic value of the policy itself increased.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/4f933f76-0493-4df8-ae7a-839f4e03abba)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/ec93423b-9417-4d86-8368-0bf25f8e3dca)

Interestingly enough, even though the policy was more valuable it didn't translate to a better performance. This is likely my fault when setting up the parameters so after making a few adjustments I got a result that somewhat made sense.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/3097c31e-05c0-4ecc-a1f0-26ea316baafb)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/74afae42-44aa-49c1-98fe-07c84e0de809)

A value loss that sharply increases and decreases only to steadily increase again overtime is vaguely in line with SAC's exploratory nature and starting entropy. This would still need changes if I were to leave it running for days on end.

## Ball Launching game

This environment was made with the PPO algorithm in mind so there wasn't too much experimenting. It was very steady and to the point - reward increases, value loss decreases, the entropy decreases the more rewards it gets, and plays almost perfectly in about 3 million steps.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/6a4123c3-674d-4b67-84fd-e8703e577c33)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/5127d740-fe8d-4237-8d5b-8280a81f5dc5)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/dbe37527-d6d8-4e53-b100-9d986f2839d2)


Now for the interesting part. How will SAC perform in an environment where exploration is barely rewarded?

The answer is miserably.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/3f01b051-0168-4a33-a63a-1027900020e1)

The first 2 tests I did, the algorithm was slowly improving but I also noticed that the episode length was increasing:

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/131c709b-1784-4832-ae76-152506d36fd4)


After checking what it is doing I found out that a lot of the time the AI didn't want to try so it just stood still... Then after adding a maximum episode length and running it again:

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/1c437d50-4899-4c0d-af5f-de4f18c85d28)

It's performing worse? And not only that, it seems to be going between going forward and then left/right. Now, this might be my fault since I didn't add a punishment for falling or being inactive, I just ended the episode which was good enough for PPO since it already found out what gives it rewards, but in SAC's case, its intrinsic reward for exploration overpowered the rewards I was giving it.

And to encourage its own exploration something happened to the entropy coefficient at ~500k steps which massively changed the policy.

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/bf97f88d-803e-4aef-8366-1de2fbb0f9bf)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/90fd527a-f91e-4eaf-84a9-674210cf23c4)

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/0d2ced50-ea41-48b8-a3db-526c596b25a6)

After a few final changes the SAC algorithm is behaving exactly like it is supposed to for its settings:

![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/18b8f473-fa20-4945-813f-f45bd095375d)
![image](https://github.com/N-Raykov/Comparing-Tools/assets/85068918/144e4720-b4fd-47d8-ab66-ce6bcc5286fb)


# Summary

In summary, SAC algorithms take ages to learn if the environment isn't designed around them and although sometimes it may achieve a better reward faster, PPO's training is a lot more consistent. Sadly I couldn't create an environment in which SAC, next time I try to do so I will keep it simpler.