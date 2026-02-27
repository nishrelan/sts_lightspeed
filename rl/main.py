import slaythespire as sts

# Create a new game
gc = sts.GameContext(sts.CharacterClass.IRONCLAD, 12345, 0)

# Get observation for neural network
nn = sts.getNNInterface()
obs = nn.getObservation(gc)  # 412-dimensional vector

print(obs)