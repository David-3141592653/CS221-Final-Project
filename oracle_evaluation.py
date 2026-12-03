# ==================================================
# TEST THE MODEL AGAINST THE ORACLE
# ==================================================

# returns a set of scores for each legal move
def oracle_analyze(sequence):
    # run solver to get score on all moves
    result = subprocess.run(
        ["./c4solver", "-a"],
        input=sequence + "\n",
        text=True,
        capture_output=True,
        cwd="/content/oracle"
    )

    scores = result.stdout.strip().split()[1:]
    return np.array([int(s) for s in scores])

"""
Analyzes action when applied to the env
ALWAYS RUN WITH env given BEFORE action applied

Returns
-- best_score - action_score
-- is_optimal
"""
def oracle_analyze_action(sequence, action):
    scores = oracle_analyze(sequence)
    return max(scores) - scores[action], max(scores) == scores[action]

# --------------------------------------------------
# SAME FUNCTIONS, BUT WORK WITH ENV
# --------------------------------------------------

def oracle_analyze_env(env):
    sequence = ''.join(str(col+1) for col in env.move_history)
    return oracle_analyze(sequence)

def oracle_analyze_env_action(env, action):
    scores = oracle_analyze_env(env)
    return max(scores) - scores[action], max(scores) == scores[action]

# ==================================================
# TEST THE MODEL AGAINST THE ORACLE
# ==================================================

"""
Metric 1:

Have model play itself starting from 10 completely uniformly at random positions
Analyze accuracy according to that

Picked first three moves as center, center, center
as the models have consistently learned those are the best moves -
variety only begins with the second player's second move
"""

def random_position(env, num_random_moves=3):
    env.reset()

    env.step(3)
    env.step(3)
    env.step(3)

    for _ in range(num_random_moves):
        legal_moves = np.flatnonzero(env.legal_mask_array())
        action = np.random.choice(legal_moves)
        _, done = env.step(action)
        if done:
            break
    return env.get_state()

# --------------------------------------------------
# EVALUATE ONE SELF-PLAY GAME
# --------------------------------------------------

def evaluate_self_play_game(env, mcts):

    done = False
    move_idx = 0

    score_differences = []
    optimal_moves = []
    num_legal_actions = [] # used to normalize accuracy based on how many options there are in later analysis (see evaluate_model_oracle)
    max_depths = []
    avg_depths = []
    move_times = []

    # identical to self_play function, essentially
    while not done:
        
        # get policy
        start_time = time.perf_counter() 
        pi, max_depth, avg_depth = mcts.search(env)
        end_time = time.perf_counter() 
        move_time = end_time - start_time

        # get temperature
        temp = get_temperature(len(env.move_history)) # include starting pos moves in temp calculation

        # get action
        action = pick_action(env, pi, temp)

        # Evaluate BEFORE applying action - see oracle_analyze documentation
        difference, is_optimal = oracle_analyze_env_action(env, action)

        score_differences.append(difference)
        optimal_moves.append(is_optimal)
        num_legal_actions.append(len(env.legal_actions()))
        max_depths.append(max_depth)
        avg_depths.append(avg_depth)
        move_times.append(move_time)

        # next position
        _, done = env.step(action)

        move_idx += 1

    return score_differences, optimal_moves, num_legal_actions, sum(max_depths)/len(max_depths), sum(avg_depths)/len(max_depths), move_times

def evaluate_random_game(env):

    done = False
    move_idx = 0

    score_differences = []
    optimal_moves = []

    # identical to self_play function, essentially
    while not done:

        # get policy
        pi = np.array([1/7,1/7,1/7,1/7,1/7,1/7,1/7])

        # get action
        action = pick_action(env, pi, 1)

        # Evaluate BEFORE applying action - see oracle_analyze documentation
        difference, is_optimal = oracle_analyze_env_action(env, action)

        score_differences.append(difference)
        optimal_moves.append(is_optimal)

        # next position
        _, done = env.step(action)

        move_idx += 1

    return score_differences, optimal_moves

def evaluate_clever_baseline_game(env):

    done = False
    move_idx = 0

    score_differences = []
    optimal_moves = []

    # identical to self_play function, essentially
    while not done:
        action = clever_baseline_action(env)

        # Evaluate BEFORE applying action - see oracle_analyze documentation
        difference, is_optimal = oracle_analyze_env_action(env, action)

        score_differences.append(difference)
        optimal_moves.append(is_optimal)

        """
        Purpose of this is to analyze accuracy on different moves of the game -
        to test the theory that the model messes up most at the beginning, when it has neither the depth
        nor strategic insight to predict the best configuration for a late endgame
        """
        

        # next position
        _, done = env.step(action)

        move_idx += 1

    return score_differences, optimal_moves

# ==================================================
# ORACLE SELF-PLAY EVALUATION
# ==================================================

def evaluate_model_oracle(env, mcts, num_positions=10):

    all_differences = []
    all_optimal = []
    all_move_times = []
    
    list_of_diffs = []
    list_of_legals = []
    list_of_optimals = [] # used for per move stats

    for i in range(num_positions):

        # Generate random starting position
        random_position(env)

        # Play a complete self-play game
        differences, optimals, num_legal_actions, avg_max_depth, avg_avg_depth, avg_move_times = evaluate_self_play_game(env, mcts)

        all_differences.extend(differences)
        all_optimal.extend(optimals)
        all_move_times.extend(avg_move_times)

        list_of_diffs.append(differences)
        list_of_optimals.append(optimals)
        list_of_legals.append(num_legal_actions)
        
        print(
            f"Game {i+1}/{num_positions} | "
            f"Moves: {len(differences)} | "
            f"Avg difference: {np.mean(differences):.3f} | "
            f"Optimal: {100*np.mean(optimals):.1f}% "
            f"Avg move time: {np.mean(avg_move_times):.3f} "
            ""
            f"Average depth of longest path in MCTS: {avg_max_depth} "
            f"Average depth of overall MCTS tree: {avg_avg_depth} "
        )

    # get averages
    avg_difference = np.mean(all_differences)
    optimal_percentage = 100 * np.mean(all_optimal)

    # --------------------------------------------------
    # PER MOVE STATS
    # --------------------------------------------------
    max_moves = max(len(game) for game in list_of_diffs)

    avg_diff_by_move = [
        np.mean([game[i] for game in list_of_diffs if len(game) > i])
        for i in range(max_moves)
    ]

    avg_optimal_by_move = [
        np.mean([
            1 if legal[i] == 1 else (optimal[i] - 1/legal[i]) / (1 - 1/legal[i]) # linear normalization such that Expected val of random = 0; perfect = 1
            for optimal, legal in zip(list_of_optimals, list_of_legals)
            if len(optimal) > i
        ])
        for i in range(max_moves)
    ]

    print("\n========== FINAL RESULTS ==========")
    print(f"Positions tested: {num_positions}")
    print(f"Total moves: {len(all_differences)}")
    print(f"Average optimal score difference: {avg_difference:.4f}")
    print(f"Percentage of optimal moves: {optimal_percentage:.2f}%")
    print()
    print(f"average differences by move:\n{avg_diff_by_move}")
    print(f"average accuracy by move (normalized over num legal moves):\n{avg_optimal_by_move}")

    return avg_difference, optimal_percentage

def evaluate_random_baseline(env, num_positions=10):

    all_differences = []
    all_optimal = []

    for i in range(num_positions):

        # Generate random starting position
        random_position(env)

        # Play a complete self-play game
        differences, optimal = evaluate_random_game(env)

        all_differences.extend(differences)
        all_optimal.extend(optimal)

        print(
            f"Game {i+1}/{num_positions} | "
            f"Moves: {len(differences)} | "
            f"Avg difference: {np.mean(differences):.3f} | "
            f"Optimal: {100*np.mean(optimal):.1f}%"
        )

    # get averages
    avg_difference = np.mean(all_differences)
    optimal_percentage = 100 * np.mean(all_optimal)

    print("\n========== FINAL RESULTS ==========")
    print(f"Positions tested: {num_positions}")
    print(f"Total moves: {len(all_differences)}")
    print(f"Average optimal score difference: {avg_difference:.4f}")
    print(f"Percentage of optimal moves: {optimal_percentage:.2f}%")

    return avg_difference, optimal_percentage

def evaluate_clever_baseline(env, num_positions=10):

    all_differences = []
    all_optimal = []

    for i in range(num_positions):

        # Generate random starting position
        random_position(env)

        # Play a complete self-play game
        differences, optimal = evaluate_clever_baseline_game(env)

        all_differences.extend(differences)
        all_optimal.extend(optimal)

        print(
            f"Game {i+1}/{num_positions} | "
            f"Moves: {len(differences)} | "
            f"Avg difference: {np.mean(differences):.3f} | "
            f"Optimal: {100*np.mean(optimal):.1f}%"
        )

    # get averages
    avg_difference = np.mean(all_differences)
    optimal_percentage = 100 * np.mean(all_optimal)

    print("\n========== FINAL RESULTS ==========")
    print(f"Positions tested: {num_positions}")
    print(f"Total moves: {len(all_differences)}")
    print(f"Average optimal score difference: {avg_difference:.4f}")
    print(f"Percentage of optimal moves: {optimal_percentage:.2f}%")

    return avg_difference, optimal_percentage

def get_mcts(epoch):
    net = AlphaNet().to(device)
    checkpoint = torch.load(f"/content/drive/MyDrive/AlphaConnects/AlphaConnect_epoch_{epoch}.pt", map_location=device)

    net.load_state_dict(checkpoint["state_dict"])

    return MCTS(net, env, sims=500)

def evaluate_model_oracle_at_epoch(epoch, num_positions=10):
    return evaluate_model_oracle(Connect4Env(), get_mcts(epoch), num_positions)


"""
avg_diff, optimal_pct = evaluate_model_oracle_at_epoch(51)
"""

"""
avg_diff, optimal_pct = evaluate_random_baseline(Connect4Env())
"""
