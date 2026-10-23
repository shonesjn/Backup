from env import EdgeEnv

env = EdgeEnv()

state, _ = env.reset()

print("\nINITIAL STATE\n")

print(state)

print("\nLength of State:")

print(len(state))

print("\n")

for action in range(3):

    print(
        f"\nACTION = {action}"
    )

    next_state, reward, _, _, info = env.step(
        action
    )

    print(
        "\nNext State:"
    )

    print(
        next_state
    )

    print(
        "\nReward:"
    )

    print(
        reward
    )

    print(
        "\nInfo:"
    )

    print(
        info
    )

    print(
        "\n"
        + "-" * 60
    )