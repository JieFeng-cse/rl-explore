# Is the new learner making real progress?

**Yes. One training recipe now solves two difficult robot tasks that used to pull the project in opposite directions. The next challenge is making skills last.**

This review covers 123 finished training runs as of 29 December 2026, 15:39 UTC. Several other runs were still underway. I also tested saved versions of the robots in new starting conditions. For tasks like walking, higher scores mean better performance. Compare scores within each task.

## What changed

The goal is to give a robot a task and let it learn by trying actions and observing the result. We want to use the same learning rules for opening a door, stacking cubes and walking. Each robot still trains from scratch. A robot that learns all three skills at once would be a different goal.

Earlier, one version opened the door almost perfectly and failed to stack cubes. A later version stacked cubes well, but the project still lacked a reliable recipe for both.

The new version called **v2_td1_fast_proj** did both. To check whether it was just lucky on the usual test, I gave each finished robot 32 new trials.

| Task | Finished training runs | Success on the usual test | Success on my new test |
|---|---:|---:|---:|
| Open the door | 3 | 48 of 48 | 96 of 96 |
| Stack the cubes | 2 | 32 of 32 | 62 of 64 |

The third cube run was still training. The new trials show that these particular robots cope with different starting conditions. We still have only two or three examples of training each skill from scratch.

One door run is worth remembering. After 1.25 million steps it still failed every test. By 2 million it passed every test. Stopping that run early would have hidden a real success.

## What we learned about how the robot learns

A robot can learn from the next reward and an estimate of what comes after it. It can also look farther along a recorded sequence and use several actual rewards.

We used to worry that looking only one step ahead made some tasks nearly impossible. In a direct test, giving the one-step learner four times as many chances to learn from the same number of interactions raised its average score on sparse Cartpole from **307 to 754**. This helped all three runs. It also helped two of three Hopper runs. It did little for Walker and cost more computation.

That changes the question. For each weak task we need to find out whether the robot ever discovered something useful, whether it learned to repeat it and whether it kept that skill.

## Three failures that look similar in a results table

**The humanoid sometimes never starts walking.** Two runs finished with scores of 656 and 746. The third stayed near 2 for the entire run. An average of 468 hides the risk of starting over and getting nowhere.

**Hopper learns and then loses the skill.** In one run I tested the saved robot from 275,000 steps and the one from 300,000 steps under the same new conditions. The score fell from 3,200 to 378. I put the earlier decision-making network back into the final robot and left everything else alone. Its score returned to 3,218. This robot already knew how to hop. I would investigate why the last training updates changed its decisions so much.

**Walker can lose the ability to use what it sees.** One final robot scored 230. I kept its decision-making network and restored the earlier system that prepares and interprets its sensor readings. It scored 4,428. That combination was an experiment to locate the problem. It does not count as a new training result.

## What is happening with the apple?

I tracked the apple itself in 64 new trials using two saved robots from training. The simulator reported a grasp for about 86 to 97 steps out of 100 on average. The apple moved roughly 23 to 25 cm closer to the bowl horizontally. While the simulator reported a grasp, the apple rose only about 4 cm at its highest point on average.

Even at its closest, it was still about 16 to 17 cm from the bowl center on average. Placement requires getting within 5 cm. Neither robot got there in these tests.

The robot has learned to move the apple partway. I would check whether it can lift the apple securely and move it the remaining distance before spending time teaching it to release. Both training runs were unfinished.

## Could the robot explore by changing how it chooses a movement?

Today the robot explores by adding small, gradually changing variations to its joint commands. Another possibility is to make a small change inside the network that chooses those commands and hold that change for 16 steps. The robot would still respond to what it sees at every step. The same internal change might make the wrist, elbow and fingers work together differently as the apple moves.

**The test is whether the robot discovers a useful movement and can repeat it after we turn the noise off.** For example, does it lift the apple higher while keeping its grip, carry it closer to the bowl and eventually place it reliably? We would compare against equally strong changes applied directly to the joints for the same duration.

This is an untested idea. The Walker experiment showed how easily a change in sensory processing can disrupt a skill. I would first vary the part of the network that chooses movements, leaving the shared interpretation of the sensors alone. The [experiment design](2026-12-29_clean_rl_diagnosis_and_design.md#exploration-through-representation-noise) also covers a direct test of changing the robot's internal picture of the scene.

## What I would do next

1. **Keep the version that opens doors and stacks cubes.** Use it as the reference for every proposed improvement.
2. **Give the promising walking version, v3_lambda_unit, a fair test.** Compare it with the reference under matching conditions. It must keep the robot skills and improve walking across repeated training runs. One Walker run scored 6,017 and another scored 218.
3. **Save the robot more often.** When a skill disappears, compare what the robot sees and what it chooses to do before and after the drop. Try one fix at a time.
4. **On the apple, measure lift and movement during training.** Compare persistent changes inside the decision-making network with persistent changes to the joint commands.

I would keep this implementation. I would judge the next version by whether more independently trained robots finish with useful skills on the same set of tasks. A new high score on one task would tell us much less.

[Detailed design and proposed experiments](2026-12-29_clean_rl_diagnosis_and_design.md) · [Evidence, methods and individual results](2026-12-29_clean_rl_audit/README.md)
